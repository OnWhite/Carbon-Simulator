import argparse
import json
import os
import sys
import time

import pytest

import rllib.experiments as ex
from rllib.progress import Progress, average_workers, superseded, thin, trim_log, write_json


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    return tmp_path


def allocation(config):
    return next(c["CarbonRedistribution"] for c in config["env"]["components"] if "CarbonRedistribution" in c)


def test_government_variants_differ_only_as_intended(runs):
    first = {d.name[:-3]: c for d, c in ex.plan_runs("governments")[:6]}
    assert set(first) == {"flat", "unregulated", "decreasing", "grandfathering", "banking", "learned"}
    assert {allocation(c)["total_idx"] for c in first.values()} == {200}
    assert {n for n, c in first.items() if c["general"]["train_planner"]} == {"learned"}
    assert allocation(first["unregulated"])["fixed_punishment"] == 0
    assert allocation(first["banking"])["banking"] is True
    flat = allocation(first["flat"])
    for name in ("unregulated", "decreasing", "grandfathering", "banking"):
        assert allocation(first[name]) != flat
        assert first[name]["agent_policy"] == first["flat"]["agent_policy"]


def test_main_experiment_uses_the_settings_of_the_pilot(runs):
    main = {d.name[:-3]: c for d, c in ex.plan_runs("governments")[:6]}
    pilot = {d.name[:-5]: c for d, c in ex.plan_runs("pilot2")[:2]}
    for name, config in pilot.items():
        for block in ("env", "agent_policy", "planner_policy"):
            assert main[name][block] == config[block]
        assert main[name]["trainer"]["num_sgd_iter"] == config["trainer"]["num_sgd_iter"] == 10


def test_tuning_shares_no_seeds_with_the_main_experiment(runs):
    seeds = {p: set(ex.load_plan(p)["seeds"]) for p in ("tune", "pilot", "governments")}
    assert not (seeds["tune"] | seeds["pilot"]) & seeds["governments"]
    assert ex.load_plan("tune")["eval_split"] == "tune"
    assert ex.load_plan("governments")["eval_split"] == "test"


def test_every_variant_gets_its_first_seed_before_any_second(runs):
    names = [d.name for d, _ in ex.plan_runs("tune")]
    assert all(n.endswith("_s101") for n in names[:6]) and len(set(names)) == 12


def test_states(runs):
    now = time.time()
    run = runs / "r"
    run.mkdir()
    base = {"state": "running", "started": now - 5000, "heartbeat": now, "step": "train"}
    assert ex.state_of(run)[0] == "waiting"
    write_json(run / "status.json", base)
    assert ex.state_of(run)[0] == "stalled"
    write_json(run / "progress.json", {"time": now})
    assert ex.state_of(run)[0] == "running"
    write_json(run / "status.json", {**base, "heartbeat": now - 999})
    assert ex.state_of(run)[0] == "died"


def test_checkpoints_stay_spread_over_training(tmp_path):
    for step in range(100, 5001, 100):
        for who in ("agent", "planner"):
            (tmp_path / f"{who}.weights.train-step-{step}").touch()
        thin(tmp_path, "*.weights.train-step-*", 6)
    kept = sorted(int(p.name.rsplit("-", 1)[1]) for p in tmp_path.glob("agent.*"))
    assert len(kept) == 6 and kept[0] == 100 and kept[-1] == 5000
    assert max(b - a for a, b in zip(kept, kept[1:])) <= 2500
    assert len(list(tmp_path.iterdir())) == 12
    assert superseded([1, 2, 3], 5) == []


def test_runaway_log_keeps_start_and_end_and_stays_writable(tmp_path):
    log = tmp_path / "log"
    with open(log, "ab") as f:
        f.write(b"START" + b"x" * 5000 + b"END")
        f.flush()
        assert trim_log(log, limit=1000, head=100, tail=100)
        f.write(b"MORE")
    text = log.read_bytes()
    assert text.startswith(b"START") and text.endswith(b"ENDMORE") and len(text) < 300


def test_worker_metrics_are_averaged():
    raw = {"worker_1/Avg_Coin_mean": 1.0, "worker_2/Avg_Coin_mean": 3.0,
           "worker_1/Avg_Coin_max": 9.0, "worker_1/Bad_mean": float("nan")}
    assert average_workers(raw) == {"Avg_Coin": 2.0}


def test_diverged_training_stops(tmp_path):
    p = Progress(tmp_path)
    p.update(1, reward_firm=float("nan"))  # nothing finished yet
    with pytest.raises(FloatingPointError):
        p.update(6, reward_firm=float("nan"))


def test_temporary_folder_is_short_enough_for_the_cluster(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "scratch_base", lambda: ex.Path("/scratch/sophialudewig"))
    assert len(str(ex.job_tmp(tmp_path)) + "/ray") <= 39


# The queue itself, with small scripts in place of training.
def fake(monkeypatch, runs, script):
    monkeypatch.setattr(ex, "scratch_base", lambda: runs / "scratch")
    monkeypatch.setattr(ex.signal, "signal", lambda *a: None)
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setattr(ex, "commands", lambda d, c: [[ex.sys.executable, "-c", script]])
    run = runs / "r"
    run.mkdir()
    (run / "config.yaml").write_text("job: {}")
    return run


def test_failed_run_is_retried_once_and_explains_itself(monkeypatch, runs):
    run = fake(monkeypatch, runs, "print('about to fail'); raise ValueError('the reason')")
    ex.run_job(run, "cpu")
    state, s = ex.state_of(run)
    assert state == "failed" and s["attempt"] == 2 and "code 1" in s["error"]
    assert "the reason" in (run / "error.txt").read_text()
    assert not list((runs / "scratch").iterdir())  # temporary files are gone


def test_successful_run(monkeypatch, runs):
    run = fake(monkeypatch, runs, "print('fine')")
    ex.run_job(run, "cpu")
    assert ex.state_of(run)[0] == "done" and not (run / "error.txt").exists()


def test_kill_group_stops_only_the_run_it_belongs_to(monkeypatch, runs):
    monkeypatch.setattr(ex, "scratch_base", lambda: runs / "scratch")
    run = runs / "r"
    child = ex.subprocess.Popen(
        [ex.sys.executable, "-c",
         "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)", str(run)],
        start_new_session=True)
    time.sleep(0.5)
    status = {"child": child.pid, "host": ex.socket.gethostname()}
    ex.kill_group(runs / "other", status)
    assert child.poll() is None
    ex.kill_group(run, status)
    assert child.wait(timeout=5) == -9


def test_stuck_step_is_killed(monkeypatch, runs):
    run = fake(monkeypatch, runs, "import time; time.sleep(60)")
    # The command must name the run, as real ones do.
    monkeypatch.setattr(ex, "commands", lambda d, c: [
        [ex.sys.executable, "-c", "import time; time.sleep(60)", str(d)]])
    monkeypatch.setattr(ex, "SPARE_HOURS", 1 / 3600)
    monkeypatch.setattr(ex, "QUICK_FAILURE", 0)
    began = time.time()
    ex.run_job(run, "cpu")
    assert time.time() - began < 20
    state, s = ex.state_of(run)
    assert state == "failed" and "stuck" in s["error"]


def test_processes_use_one_thread(monkeypatch, runs):
    run = fake(monkeypatch, runs, "import os; print('threads', os.environ['OMP_NUM_THREADS'])")
    ex.run_job(run, "cpu")
    assert "threads 1" in (run / "stdout.log").read_text()


def test_only_greedy_evaluations_are_redone(monkeypatch, runs, capsys):
    outdated, current = [d for d, _ in ex.plan_runs("tune")[:2]]
    for d, sampled in ((outdated, False), (current, True)):
        d.mkdir(parents=True)
        write_json(d / "status.json", {"state": "done", "started": 0})
        write_json(d / "evaluation.json", {"sampled_actions": sampled, "old": True})
    script = "import sys; open(sys.argv[1] + '/evaluation.json', 'w').write('{\"sampled_actions\": true}')"
    monkeypatch.setattr(ex, "commands", lambda d, c: [["false"], [sys.executable, "-c", script, str(d)]])
    ex.evaluate(argparse.Namespace(plans=["tune"], check=False, jobs=2))
    assert "1 evaluations to do" in capsys.readouterr().out
    assert ex.evaluated(outdated)
    assert json.loads((outdated / "evaluation_greedy.json").read_text())["old"]
    assert json.loads((current / "evaluation.json").read_text())["old"]
