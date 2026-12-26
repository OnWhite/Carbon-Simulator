"""Compare variants across training seeds.

    PYTHONPATH=. python rllib/compare.py \
        flat=rllib/exp/flat_s1,rllib/exp/flat_s2 learned=rllib/exp/learned_s1,...

The first variant is the reference. Each run needs an evaluation.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from rllib.stats import difference, interval


def load_group(run_dirs):
    """Per metric, one value per training seed (the mean over its episodes)."""
    runs = [json.loads((Path(d) / "evaluation.json").read_text()) for d in run_dirs]
    seeds = [r["training_seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"the same training seed appears twice: {seeds}")
    protocol = {(tuple(e["seed"] for e in r["episodes"]), r["sampled_actions"]) for r in runs}
    if len(protocol) != 1:
        raise ValueError("runs were evaluated on different episodes or in different modes")
    metrics = [k for k in runs[0]["episodes"][0] if k != "seed"]

    def mean(run, metric):
        values = np.array([e[metric] for e in run["episodes"]], dtype=float)
        return float(np.nanmean(values)) if not np.isnan(values).all() else float("nan")

    return {m: [mean(r, m) for r in runs] for m in metrics}, protocol.pop()


def table(groups):
    """Markdown table: mean [95% interval], and the difference to the reference."""
    loaded = {name: load_group(dirs) for name, dirs in groups.items()}
    if len({p for _, p in loaded.values()}) != 1:
        raise ValueError("variants were evaluated on different episodes or in different modes")
    names = list(loaded)
    data = {name: values for name, (values, _) in loaded.items()}
    fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
    head = [f"{n} (n={len(groups[n])})" for n in names] + [f"{n} - {names[0]}" for n in names[1:]]
    lines = ["| metric | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    for m in data[names[0]]:
        cells = [fmt(interval(data[n][m])) for n in names]
        cells += [fmt(difference(data[names[0]][m], data[n][m])) for n in names[1:]]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    for name, dirs in groups.items():
        for d in dirs:
            reached = json.loads((Path(d) / "evaluation.json").read_text()).get("labour_weight")
            if reached is not None and reached < 0.95:
                lines.append(f"\nWARNING: {name}, {Path(d).name}: training only reached {reached:.0%} "
                             "of the labour cost used here, so it needs a longer run")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(table({name: dirs.split(",") for name, dirs in (a.split("=", 1) for a in sys.argv[1:])}))
