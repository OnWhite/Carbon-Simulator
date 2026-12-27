"""Run, monitor and compare experiment plans (rllib/plans/*.yaml).

    export PYTHONPATH=.
    python rllib/experiments.py show    tune              # what would run, how long
    python rllib/experiments.py check   tune --gpus 0,1   # a tiny version of every variant
    python rllib/experiments.py start   tune --gpus 0,1,2,3
    python rllib/experiments.py status  tune [--watch]
    python rllib/experiments.py errors  tune              # why runs failed
    python rllib/experiments.py stop    tune [run ...]    # finish cleanly, or --now to kill
    python rllib/experiments.py compare tune              # table with intervals
    python rllib/experiments.py evaluate tune --jobs 4    # redo outdated evaluations, on the CPU

`start` returns at once and keeps going after you log out. Running it again
continues the plan: finished runs are skipped. Several plans run in order:
`start tune pilot`. Results are in runs/<plan>/<variant>_s<seed>/.
"""
import argparse
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import sys

import time
from pathlib import Path

import yaml

from rllib.config import load_run_config, merge
from rllib.progress import read_json, size_mb, trim_log, write_json

REPO = Path(__file__).resolve().parents[1]
PLANS = REPO / "rllib" / "plans"
RUNS = Path(os.environ.get("CARBON_RUNS", REPO / "runs"))
HEARTBEAT = 20          # seconds between signs of life
DEAD_AFTER = 180        # no sign of life from the job itself
STALLED_AFTER = 1200    # the job lives, but training does not advance
SPARE_HOURS = 1.0       # a step this far over its budget is stuck and gets killed
QUICK_FAILURE = 900     # only failures within 15 minutes are retried


# ---------------------------------------------------------------- plans

def load_plan(name):
    plan = yaml.safe_load((PLANS / f"{name}.yaml").read_text())
    plan.setdefault("kind", "marl")
    plan.setdefault("eval_episodes", 100)
    plan.setdefault("eval_split", "test")
    return plan


def plan_runs(name, check=False):
    """[(run_dir, config)] in launch order: every variant's first seed comes first."""
    plan = load_plan(name)
    folder = RUNS / (f"{name}-check" if check else name)
    base = load_run_config((PLANS / plan["base"]).resolve())
    out = []
    for seed in plan["seeds"][:1] if check else plan["seeds"]:
        for variant, override in plan["variants"].items():
            config = merge(merge(base, plan.get("common") or {}), override or {})
            config["job"] = {
                "plan": name, "variant": variant, "seed": seed, "kind": plan["kind"],
                "hours": plan["hours"], "eval_episodes": plan["eval_episodes"],
                "eval_split": plan["eval_split"]}
            if plan["kind"] == "marl":
                config = merge(config, {"general": {"max_hours": plan["hours"]},
                                        "trainer": {"seed": seed}})
            if check:
                config["job"].update(hours=0.2, eval_episodes=2)
                config = merge(config, {"general": {"max_iterations": 2, "max_hours": 0.2}})
            out.append((folder / f"{variant}_s{seed}", config))
    return out


def commands(run_dir, config):
    """The processes of one run, in order."""
    job, py = config["job"], [sys.executable, "-u"]
    if job["kind"] == "validation":
        return [py + ["rllib/RL/train_v2.py", "--run_dir", str(run_dir),
                      "--config", str(run_dir / "config.yaml"), "--seed", str(job["seed"]),
                      "--max-hours", str(job["hours"]),
                      "--iterations", str(config.get("general", {}).get("max_iterations", 200))]]
    return [py + ["rllib/training_script.py", "--run_dir", str(run_dir)],
            py + ["rllib/evaluate.py", "--run_dir", str(run_dir),
                  "--episodes", str(job["eval_episodes"]), "--split", job["eval_split"]]]


# ------------------------------------------------------------ one run

def scratch_base():
    """Where temporary files go. On the cluster /tmp is shared and often full."""
    user = os.environ.get("USER", "user")
    for base in (os.environ.get("CARBON_TMP"), f"/scratch/{user}", f"/tmp/carbon_{user}"):
        try:
            Path(base).mkdir(parents=True, exist_ok=True)
            if os.access(base, os.W_OK):
                return Path(base)
        except (OSError, TypeError):
            continue
    sys.exit("no writable folder for temporary files; set CARBON_TMP")


def job_tmp(run_dir):
    # Ray needs its folder (this plus "/ray") to have at most 39 characters.
    return scratch_base() / ("cb_" + hashlib.sha1(str(Path(run_dir).resolve()).encode()).hexdigest()[:6])


def kill_group(run_dir, status):
    """Kill the training process with all its Ray workers; SIGTERM is not enough.

    The command is checked first, in case the id now belongs to something else.
    """
    pid = status.get("child")
    if not pid or status.get("host") != socket.gethostname():
        return
    # The main process may be gone while its workers live, so look at the group.
    # Two -o options: Linux reads "pgid=,command=" as one column with a title.
    listing = subprocess.run(["ps", "-A", "-ww", "-o", "pgid=", "-o", "command="], capture_output=True, text=True).stdout
    members = [line.split(None, 1)[-1] for line in listing.splitlines() if line.split(None, 1)[0] == str(pid)]
    if any(str(run_dir) in m or job_tmp(run_dir).name in m or m.startswith("ray::") for m in members):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def job_env(tmp, gpu):
    env = {**os.environ, "PYTHONPATH": str(REPO), "CARBON_TMP": str(tmp), "RAY_TMPDIR": str(tmp),
           "TMPDIR": str(tmp), "RAY_ROTATION_MAX_BYTES": "10000000", "RAY_ROTATION_BACKUP_COUNT": "1",
           # Ray refuses to spill on disks over 95% full, however large they are.
           # disk_problem() checks the free space in GB instead.
           "RAY_local_fs_capacity_threshold": "0.99"}
    # The networks are tiny. By default each process starts a thread per core, and
    # on a shared machine with 128 cores they mostly wait for each other.
    env.update({name: "1" for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    if gpu != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def run_job(run_dir, gpu):
    """Train and evaluate one run, reporting state in status.json throughout."""
    run_dir = Path(run_dir).resolve()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    tmp = job_tmp(run_dir)
    # Turn a kill into a normal exit, so that the temporary files are removed.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    log = run_dir / "stdout.log"
    status = {"state": "running", "started": time.time(), "runner": os.getpid(),
              "gpu": gpu, "attempt": 1, "host": socket.gethostname()}

    def report(**changes):
        status.update(changes, heartbeat=time.time())
        write_json(run_dir / "status.json", status)

    env = job_env(tmp, gpu)

    def execute():
        for step, command in zip(("train", "evaluate"), commands(run_dir, config)):
            report(step=step)
            with open(log, "ab") as f:
                f.write(f"\n=== {step}: {' '.join(command)}\n".encode())
                f.flush()
                process = subprocess.Popen(command, cwd=REPO, env=env, stdout=f, stderr=f,
                                           start_new_session=True)
            report(child=process.pid)
            hours = SPARE_HOURS + (config["job"].get("hours", 0) if step == "train" else 0)
            deadline = time.time() + hours * 3600
            while process.poll() is None:
                time.sleep(min(HEARTBEAT, 2 if time.time() - status["started"] < 60 else HEARTBEAT))
                report()
                trim_log(log)
                if time.time() > deadline:
                    kill_group(run_dir, status)
                    process.wait()
                    return f"{step} was stuck: killed after {hours:g} h"
            kill_group(run_dir, status)  # leftover Ray workers
            if process.returncode:
                return f"{step} exited with code {process.returncode}"
        return None

    try:
        while True:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            began = time.time()
            error = execute()
            if error is None:
                break
            save_error(run_dir, tmp, error)
            if status["attempt"] >= 2 or time.time() - began > QUICK_FAILURE:
                break
            report(attempt=status["attempt"] + 1)
        if error is None and os.environ.get("WANDB_MODE", "online") == "online":
            # Uploaded. All metrics are also kept locally in progress.jsonl.
            shutil.rmtree(run_dir / "wandb", ignore_errors=True)
        report(state="failed" if error else "done", error=error, finished=time.time())
    except Exception as e:
        report(state="failed", error=f"job runner: {e!r}", finished=time.time())
        raise
    finally:
        kill_group(run_dir, status)
        shutil.rmtree(tmp, ignore_errors=True)


def save_error(run_dir, tmp, error):
    """Keep what is needed for debugging before Ray's temp folder is removed."""
    def tail(path, n):
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200_000))
            return "\n".join(f.read().decode(errors="replace").splitlines()[-n:])

    parts = [error, "\n--- end of stdout.log", tail(run_dir / "stdout.log", 150)]
    logs = [p for p in tmp.glob("**/logs/*") if p.is_file() and not p.is_symlink()
            and p.suffix in (".err", ".out") and p.stat().st_size]
    for path in sorted(logs, key=lambda p: p.stat().st_mtime)[-6:]:
        parts += [f"\n--- {path.name}", tail(path, 40)]
    with open(run_dir / "error.txt", "w") as f:
        f.write("\n".join(parts))


# ------------------------------------------------------------ the queue

def state_of(run_dir):
    s = read_json(run_dir / "status.json")
    if not s:
        return "waiting", s
    state = s["state"]
    if state == "running":
        if time.time() - s["heartbeat"] > DEAD_AFTER:
            state = "died"
        else:
            last = max(read_json(run_dir / "progress.json").get("time", 0), s["started"])
            if s.get("step") == "train" and time.time() - last > STALLED_AFTER:
                state = "stalled"
    return state, s


def free_gb(path):
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def disk_problem(args):
    for place in (RUNS, scratch_base()):
        if free_gb(place) < args.min_free_gb:
            return f"only {free_gb(place):.0f} GB free at {place} (need {args.min_free_gb:g})"
    used = size_mb(RUNS) / 1000
    if used > args.max_gb:
        return f"runs/ uses {used:.1f} GB (limit {args.max_gb:g})"
    return None


def schedule(args):
    """Fill the slots until every run of every plan is finished."""
    slots = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
    queue = [run for plan in args.plans for run in plan_runs(plan, args.check)]
    here = RUNS / "queue.json"
    stop = RUNS / "STOP"
    children = []
    while True:
        states = {d: state_of(d) for d, _ in queue}
        busy = [s["gpu"] for state, s in states.values() if state in ("running", "stalled")]
        waiting = [(d, c) for d, c in queue if states[d][0] == "waiting"]
        problem = disk_problem(args)
        write_json(here, {"heartbeat": time.time(), "slots": len(slots), "plans": args.plans,
                          "waiting": len(waiting), "problem": problem, "check": args.check})
        if stop.exists() or not (waiting or busy):
            break
        free = list(slots)
        for gpu in busy:
            if gpu in free:
                free.remove(gpu)
        if waiting and free and not problem:
            run_dir, config = waiting[0]
            if free[0] == "cpu" and "trainer" in config:
                config["trainer"]["num_gpus"] = 0
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            write_json(run_dir / "status.json", {
                "state": "running", "started": time.time(), "heartbeat": time.time(), "gpu": free[0]})
            children.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "_job", str(run_dir), free[0]], cwd=REPO,
                start_new_session=True, stdout=open(RUNS / "queue.log", "ab"), stderr=subprocess.STDOUT))
            time.sleep(1 if args.check else 15)  # stagger Ray start-ups
        else:
            time.sleep(3 if args.check else HEARTBEAT)
        for child in children:
            child.poll()
    write_json(here, {**read_json(here), "finished": time.time()})


def queue_alive():
    q = read_json(RUNS / "queue.json")
    return bool(q) and not q.get("finished") and time.time() - q["heartbeat"] < DEAD_AFTER


def start(args):
    if queue_alive():
        sys.exit("a queue is already running; see `status`, or `stop` it first")
    RUNS.mkdir(parents=True, exist_ok=True)
    if args.check:
        for plan in args.plans:
            shutil.rmtree(RUNS / f"{plan}-check", ignore_errors=True)
    (RUNS / "STOP").unlink(missing_ok=True)
    for run_dir, _ in [r for p in args.plans for r in plan_runs(p, args.check)]:
        state = state_of(run_dir)[0]
        if state == "died":
            kill_group(run_dir.resolve(), state_of(run_dir)[1])  # it may have outlived its runner
        if state == "died" or (args.retry and state in ("failed", "stopped")):
            # Keep the evidence, but let the run start afresh.
            n = 1
            while (old := run_dir.with_name(f"{run_dir.name}.old{n}")).exists():
                n += 1
            run_dir.rename(old)
            shutil.rmtree(job_tmp(run_dir), ignore_errors=True)
    if len(str(job_tmp(RUNS)) + "/ray") > 39:
        sys.exit(f"{scratch_base()} is too long for Ray; set CARBON_TMP to a shorter folder")
    problem = disk_problem(args)
    if problem:
        sys.exit(f"not starting: {problem}")
    if os.environ.get("WANDB_MODE", "online") == "online" and not os.environ.get("WANDB_API_KEY"):
        import netrc
        try:
            found = netrc.netrc().authenticators("api.wandb.ai")
        except (OSError, netrc.NetrcParseError):
            found = None
        if not found:
            sys.exit("no W&B login found: run `wandb login`, or set WANDB_MODE=offline")
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=REPO,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("WARNING: uncommitted changes, so results cannot be traced to a commit")
    if args.foreground or args.check:
        schedule(args)
        return status(args)
    with open(RUNS / "queue.log", "ab") as f:
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "_schedule", *sys.argv[2:]], cwd=REPO,
                         start_new_session=True, stdin=subprocess.DEVNULL, stdout=f, stderr=f)
    print(f"started in the background; safe to log out. Follow it with:\n"
          f"  python rllib/experiments.py status {' '.join(args.plans)} --watch")


# ------------------------------------------------------------ monitoring

def hm(seconds):
    return f"{int(seconds // 3600)}h{int(seconds % 3600 // 60):02d}"


def status(args):
    counts, lines, left = {}, [], 0.0
    for plan in args.plans:
        for run_dir, config in plan_runs(plan, args.check):
            state, s = state_of(run_dir)
            counts[state] = counts.get(state, 0) + 1
            p = read_json(run_dir / "progress.json")
            budget = config["job"]["hours"] * 3600
            took = (s.get("finished") or time.time()) - s["started"] if s else 0
            if state == "waiting":
                left += budget
            elif state in ("running", "stalled"):
                left += max(0, budget - took)
            note = s.get("error") or ""
            if state in ("running", "stalled"):
                note = s.get("step", "starting")
                if p:
                    note += f", last update {int(time.time() - p['time'])}s ago"
            reward = f"{p['reward_firm']:.3g}" if "reward_firm" in p else "-"
            labour = f"{100 * p['labour_weight']:.0f}%" if "labour_weight" in p else "-"
            lines.append(f"{plan + '/' + run_dir.name:<34} {state:<8} {hm(took) if s else '-':>6} "
                         f"{p.get('iteration', '-'):>6} {p.get('env_steps', 0) / 1e6:>7.2f}M {reward:>8} "
                         f"{labour:>6} {size_mb(run_dir):>6.0f}  {note}")
    print(f"{'RUN':<34} {'STATE':<8} {'TIME':>6} {'ITER':>6} {'STEPS':>8} {'REWARD':>8} {'LABOUR':>6} {'MB':>6}  NOTE")
    print("\n".join(lines))
    q = read_json(RUNS / "queue.json")
    print("\n" + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    if queue_alive():
        end = time.localtime(time.time() + left / q["slots"])
        print(f"queue: running, {q['slots']} at a time, training ends about {time.strftime('%a %H:%M', end)}")
        if q.get("problem"):
            print(f"queue: PAUSED, {q['problem']}")
    elif counts.get("waiting"):
        print("queue: NOT running, but runs are waiting. `start` continues the plan.")
    print(f"disk: runs/ uses {size_mb(RUNS) / 1000:.2f} GB; {free_gb(RUNS):.0f} GB free there, "
          f"{free_gb(scratch_base()):.0f} GB free for temporary files")


def stop(args):
    if not args.runs:
        (RUNS / "STOP").touch()
        print("no further runs will be started")
    for plan in args.plans:
        for run_dir, _ in plan_runs(plan, args.check):
            state, s = state_of(run_dir)
            if state not in ("running", "stalled") or (args.runs and run_dir.name not in args.runs):
                continue
            if args.now:
                if s.get("host", socket.gethostname()) != socket.gethostname():
                    print(f"{run_dir.name} runs on {s['host']}; run this there")
                    continue
                if "runner" in s:
                    try:
                        os.kill(s["runner"], signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    time.sleep(3)
                kill_group(run_dir.resolve(), s)
                write_json(run_dir / "status.json", {**s, "state": "stopped", "finished": time.time()})
                print(f"killed {run_dir.name}")
            else:
                (run_dir / "STOP").touch()
                print(f"{run_dir.name} will save, evaluate and finish")


def errors(args):
    for plan in args.plans:
        for run_dir, _ in plan_runs(plan, args.check):
            if (run_dir / "error.txt").exists():
                text = (run_dir / "error.txt").read_text()
                print(f"\n##### {run_dir}/error.txt (last 25 lines of stdout)\n")
                print("\n".join(text.split("\n--- ")[1].splitlines()[-25:]) if "\n--- " in text else text)


def evaluated(run_dir):
    """Older evaluations always took the most likely action; those do not count."""
    return read_json(run_dir / "evaluation.json").get("sampled_actions") is True


def evaluate(args):
    """Redo missing or outdated evaluations of finished runs, without training."""
    todo = [(d, c) for plan in args.plans if load_plan(plan)["kind"] != "validation"
            for d, c in plan_runs(plan, args.check) if state_of(d)[0] == "done" and not evaluated(d)]
    print(f"{len(todo)} evaluations to do, {args.jobs} at a time", flush=True)
    running, failed = [], 0

    def end(process, tmp):
        try:
            os.killpg(process.pid, signal.SIGKILL)  # leftover Ray processes
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
        shutil.rmtree(tmp, ignore_errors=True)

    try:
        while todo or running:
            while todo and len(running) < args.jobs:
                run_dir, config = todo.pop(0)
                old = run_dir / "evaluation.json"
                if old.exists():
                    old.replace(run_dir / "evaluation_greedy.json")
                tmp = job_tmp(run_dir)
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                with open(run_dir / "evaluate.log", "wb") as f:
                    process = subprocess.Popen(commands(run_dir, config)[-1], cwd=REPO, env={**job_env(tmp, "cpu"), "CUDA_VISIBLE_DEVICES": ""},
                                               stdout=f, stderr=f, start_new_session=True)
                running.append((run_dir, process, tmp, time.time()))
            time.sleep(1)
            for job in list(running):
                run_dir, process, tmp, began = job
                stuck = time.time() - began > SPARE_HOURS * 3600
                if process.poll() is None and not stuck:
                    continue
                running.remove(job)
                end(process, tmp)
                ok = evaluated(run_dir)
                failed += not ok
                print(f"{run_dir.parent.name}/{run_dir.name}: "
                      + (f"done after {hm(time.time() - began)}" if ok else f"FAILED, see {run_dir}/evaluate.log"),
                      flush=True)
    finally:
        for _, process, tmp, _ in running:
            end(process, tmp)
    if failed:
        sys.exit(f"{failed} failed")


def compare(args):
    from rllib.compare import table
    for plan in args.plans:
        if load_plan(plan)["kind"] == "validation":
            compare_validation(plan, args.check)
            continue
        groups, missing = {}, []
        for run_dir, config in plan_runs(plan, args.check):
            if evaluated(run_dir):
                groups.setdefault(config["job"]["variant"], []).append(run_dir)
            else:
                missing.append(run_dir.name)
        print(f"\n## {plan}\n")
        print(table(groups) if groups else "no evaluated runs yet")
        if missing:
            print(f"\nNot included, no current evaluation (see `evaluate`): {', '.join(missing)}")


def compare_validation(plan, check):
    from rllib.stats import interval
    print(f"\n## {plan}\n\n| seed | optimum | learned | regret | same action (visited states) |\n|---|---|---|---|---|")
    regret = []
    for run_dir, config in plan_runs(plan, check):
        r = read_json(run_dir / "verification.json")
        if r:
            regret.append(100 * r["rel_regret"])
            print(f"| {config['job']['seed']} | {r['v_star']:.3f} | {r['v_pi']:.3f} | {regret[-1]:.2f}% "
                  f"| {100 * r['agree_occupancy_weighted']:.1f}% |")
    if regret:
        print("\nmean regret {:.2f}% [{:.2f}, {:.2f}]".format(*interval(regret)))


def show(args):
    slots = len(args.gpus.split(",")) * args.per_gpu
    total = 0.0
    for plan in args.plans:
        runs = plan_runs(plan, args.check)
        hours = sum(c["job"]["hours"] for _, c in runs)
        total += hours
        print(f"{plan}: {len(runs)} runs x {runs[0][1]['job']['hours']} h")
        for run_dir, _ in runs:
            print(f"  {run_dir.name}")
    print(f"about {total / slots:.1f} h of training with {slots} at a time, plus start-up and evaluation")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_job":
        return run_job(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = {"show": show, "check": start, "start": start, "status": status, "errors": errors,
               "stop": stop, "compare": compare, "evaluate": evaluate, "_schedule": schedule}
    ap.add_argument("action", choices=actions, metavar="action")
    ap.add_argument("plans", nargs="+", help="plan name(s); for `stop`, run names may follow")
    ap.add_argument("--gpus", default="0,1,2,3", help="GPU ids, or `cpu`")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=20)
    ap.add_argument("--max-gb", type=float, default=20, help="limit for everything in runs/")
    ap.add_argument("--retry", action="store_true", help="also restart failed and stopped runs")
    ap.add_argument("--foreground", action="store_true", help="do not detach (for sbatch)")
    ap.add_argument("--checks", dest="check", action="store_true", help="refer to the check runs")
    ap.add_argument("--jobs", type=int, default=4, help="evaluations at a time, for `evaluate`")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--now", action="store_true")
    args = ap.parse_args()
    args.check = args.check or args.action == "check"
    known = {p.stem for p in PLANS.glob("*.yaml")}
    args.runs = [p for p in args.plans if p not in known]
    args.plans = [p for p in args.plans if p in known]
    if not args.plans or (args.runs and args.action != "stop"):
        ap.error(f"unknown plan; available: {', '.join(sorted(known))}")
    if args.watch:
        try:
            while True:
                print("\033[2J\033[H", end="")
                status(args)
                time.sleep(30)
        except KeyboardInterrupt:
            return
    actions[args.action](args)


if __name__ == "__main__":
    main()
