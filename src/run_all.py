"""Do every run of the experiment, one after another.

    python -m src.run_all --data-root /kaggle/input

Finished runs are skipped, so the command can be repeated after an interruption. All runs
of seed 0 come first, which leaves a complete small experiment if time runs out.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BACKGROUNDS = ["original", "removed"]
FEDERATED = [  # (Dirichlet alpha or None for IID, algorithm)
    (None, "fedavg"), (0.5, "fedavg"), (0.1, "fedavg"), (0.1, "fedprox"),
    (None, "local"), (0.5, "local"), (0.1, "local"),
]


def split_name(alpha):
    return "iid" if alpha is None else f"alpha{alpha:g}"


def all_jobs(seeds, results):
    """List (folder, command arguments) for every run."""
    jobs = []
    for seed in seeds:
        for background in BACKGROUNDS:
            folder = Path(results) / f"central_{background}_seed{seed}"
            jobs.append((folder, ["src.train_central", "--out", str(folder), "--background", background,
                                  "--seed", str(seed)]))
            for alpha, algorithm in FEDERATED:
                folder = Path(results) / f"{split_name(alpha)}_{algorithm}_{background}_seed{seed}"
                command = ["src.fl_sim", "--results", str(results), "--background", background,
                           "--seed", str(seed), "--algorithm", algorithm]
                jobs.append((folder, command + ([] if alpha is None else ["--alpha", str(alpha)])))
    return jobs


def finished(folder, rounds):
    """True if this run completed with the same number of rounds (or epochs)."""
    path = folder / "metrics.json"
    if not path.exists():
        return False
    config = json.loads(path.read_text())["config"]
    return config.get("rounds", config.get("epochs")) == rounds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--cache", default="cache")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=40, help="rounds, and epochs for the centralised model")
    p.add_argument("--max-hours", type=float, default=10.5, help="start no new run after this long")
    args = p.parse_args(argv)

    start = time.time()
    jobs = all_jobs(args.seeds, args.results)
    for number, (folder, command) in enumerate(jobs, 1):
        label = f"[{number}/{len(jobs)}] {folder.name}"
        if finished(folder, args.rounds):
            print(label, "already done", flush=True)
            continue
        if time.time() - start > args.max_hours * 3600:
            print(f"Stopping before {label}: the time limit is reached. Run again to continue.")
            break
        length = "--epochs" if command[0] == "src.train_central" else "--rounds"
        t = time.time()
        done = subprocess.run(
            [sys.executable, "-m", *command, "--data-root", args.data_root, "--cache", args.cache,
             length, str(args.rounds)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode != 0:
            print(done.stdout[-5000:])
            raise SystemExit(f"{label} failed; its log is above.")
        print(f"{label} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
