# Experiment plan (cap and trade)

| Order | Plan | Question | Runs | Hours each |
|---|---|---|---|---|
| 1 | `validation` | Does PPO find the exact optimum of the hard problem? | 5 seeds | 0.5 |
| 2 | `tune` | Which PPO settings work best? | 6 settings x 2 seeds | 1.5 |
| 3 | `pilot` | Do five-firm runs converge in time? How much do seeds vary? | 2 governments x 2 seeds | 4 |
| 4 | `tune2` | Which settings make firms learn to research? | 5 settings x 3 seeds | 4 |
| 5 | `tune3` | The same after fixing the network's memory | 4 settings x 3 seeds | 4 |
| 6 | `pilot2` | Do five firms learn to research, in 8 hours? | 2 governments x 2 seeds | 8 |
| 7 | `governments` | How do the governments compare? | 6 governments x 5 seeds | 5 |

1 to 3 were the first night. They showed that `governments` has to wait:

- Two hand-written rules are the bar (`python rllib/reference.py tune2`). With one
  firm, never researching gives a utility of 85, researching first gives 145;
  with five firms (`reference.py pilot`) 85 and 121. The trained firms reached 46
  to 108 with one firm, and at most 70 with five.
- Research was usually dropped while the labour cost warmed up, and never came
  back. No five-firm run researched, and their rewards had levelled off.
- The learned government still explored a lot when the pilot ended. Its entropy
  schedule counts the steps of all agents: 5.5 million environment steps are 33
  million of the 50 million it needs. Shorten it before the next pilot.

`tune2` found no good setting either: only `passes5` and `explore` learned to
research, in two of three seeds. Looking for the reason uncovered a bug in the
network (see CHANGES.md): `tune`, `pilot` and `tune2` trained with a broken memory.
`tune3` repeats the promising settings.

In `tune3`, `passes10` and `explore` both reached a utility of 140 and researched
in all three seeds (rules: 85 and 145). `passes10` is used from here on. The two
are tied, but its seeds differ less, it leaves fewer emissions uncovered, and it
has no schedule that would have to be adapted to five firms. `passes5`, the same
in `tune2` and `tune3`, rose from 98 to 119 after the fix; with three seeds that
difference is not statistically clear.

`pilot2` repeats the pilot with this setting and decides the hours for `governments`.

## Commands

    export PYTHONPATH=.
    python rllib/experiments.py check validation tune pilot      # tiny version of every run
    python rllib/experiments.py start validation tune pilot      # returns; safe to log out
    python rllib/experiments.py status validation tune pilot --watch
    python rllib/experiments.py errors validation tune pilot
    python rllib/experiments.py compare validation tune pilot

Default: GPUs 0-3, one run each, about 8 CPU cores per run. Change with
`--gpus 0,1 --per-gpu 2`. Under Slurm, use `start ... --foreground` inside the
job; submitting it again continues with the runs that are missing.

## Rules for seeds and tuning

- Tuning and pilots use training seeds 101 to 103 and their own evaluation
  episodes. Results use seeds 1 to 5 and the test episodes.
- Tune once, with one firm and a fixed government. Use the chosen settings for
  every government, so none is tuned more than another.
- Two seeds only rule out bad settings. If the best ones are close, keep the
  baseline or add seeds 103 to 105 to the plan and run `start tune` again.
- Evaluation samples the actions, as training does. Taking only the most likely
  action measures a different policy: a firm may then build once and stop.
  `evaluate` redoes evaluations made before this was changed.
- The unit of evidence is the training seed, not the episode.
- `LABOUR` in `status` must reach about 100%. Below 95%, training used cheaper
  labour than evaluation; `compare` warns, and the run needs more hours.

## Before starting `governments`

1. The settings in `rllib/plans/governments.yaml` must equal those of `pilot2`.
2. Check in `pilot2`'s `progress.jsonl` that rewards have levelled off. If
   not, raise `hours`.
3. If two seeds of one government differ more than the governments do, five
   seeds will not be enough.

## What is stored

| Kept per run | For |
|---|---|
| `config.yaml`, `manifest.json` | exact settings and commit |
| `progress.jsonl` | all metrics, every 10 iterations |
| 6 checkpoints, spread over training | evaluation, going back in time |
| 5 full episode logs, spread over training | what the firms actually did |
| `stdout.log`, at most 20 MB (start and end stay) | debugging |
| `error.txt`, only after a crash | end of the log and of Ray's worker logs |
| `evaluation.json` | results |

Ray's temporary files go to `/scratch/$USER/cb_*` and are deleted after each
run. Local W&B files are deleted after a successful run with W&B online.
No new run starts if less than 20 GB is free or `runs/` exceeds 20 GB
(`--min-free-gb`, `--max-gb`); running ones continue.
