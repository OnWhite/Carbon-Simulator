"""What a run reports about itself, and how it limits what it keeps on disk."""
import json
import math
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path


def write_json(path, data):
    """Atomic, so a reader or a full disk never leaves half a file."""
    tmp = Path(f"{path}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, default=str))
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


class Progress:
    """progress.json: the latest state. progress.jsonl: history of all metrics."""

    def __init__(self, run_dir, every=10):
        self.dir, self.every, self.start = Path(run_dir), every, time.time()

    def update(self, iteration, metrics=None, **fields):
        for name, value in fields.items():
            if name.startswith("reward") and not math.isfinite(value) and iteration > 5:
                raise FloatingPointError(f"{name} is {value} at iteration {iteration}")
        row = {"iteration": iteration, "elapsed": round(time.time() - self.start, 1), **fields}
        write_json(self.dir / "progress.json", {**row, "time": time.time()})
        if iteration % self.every == 0 or iteration == 1:
            row.update({k: float(f"{v:.5g}") for k, v in (metrics or {}).items()})
            with open(self.dir / "progress.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

    def stop_requested(self):
        return (self.dir / "STOP").exists()


def average_workers(custom_metrics):
    """One value per metric instead of one per worker; keeps only the means."""
    values = defaultdict(list)
    for key, value in custom_metrics.items():
        if key.endswith("_mean") and value is not None and math.isfinite(value):
            values[re.sub(r"^worker_\d+/", "", key[:-len("_mean")])].append(float(value))
    return {k: sum(v) / len(v) for k, v in values.items()}


def superseded(steps, keep):
    """Steps to delete so that at most `keep` remain, evenly spread.

    The first and last are always kept, so the whole training stays visible.
    """
    kept, drop = sorted(set(steps)), []
    while len(kept) > max(2, keep):
        i = min(range(1, len(kept) - 1), key=lambda i: kept[i + 1] - kept[i - 1])
        drop.append(kept.pop(i))
    return drop


def thin(folder, pattern, keep):
    """Apply `superseded` to files or folders whose name ends in a step number."""
    by_step = defaultdict(list)
    for path in Path(folder).glob(pattern):
        by_step[int(re.search(r"(\d+)$", path.name).group(1))].append(path)
    for step in superseded(by_step, keep):
        for path in by_step[step]:
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def trim_log(path, limit=20_000_000, head=1_000_000, tail=5_000_000):
    """Cut the middle out of a runaway log; the start and the end stay.

    The writer must have opened the file in append mode.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size <= limit:
        return False
    with open(path, "r+b") as f:
        first = f.read(head)
        f.seek(-tail, os.SEEK_END)
        last = f.read()
        f.seek(0)
        f.write(first + b"\n\n[... log trimmed here ...]\n\n" + last)
        f.truncate()
    return True


def size_mb(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total / 1e6
