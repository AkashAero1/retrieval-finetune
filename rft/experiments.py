"""Run the whole experiment grid: train every setting with 3 seeds, evaluate on val and test.

The val scores pick the setting that goes into Agent Nexus (rft.report); the test scores
are what gets reported.

Each step runs as its own process (frees GPU memory between runs) and is skipped if its
output already exists, so you can stop and resume.

    uv run python -m rft.experiments            # everything
    uv run python -m rft.experiments --only bi-hard ce
    uv run python -m rft.report                 # then build the table
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from rft.config import RUNS, SEEDS

# setting -> (training command, or None; which bi-encoder and cross-encoder to evaluate with)
# "{bi}" / "{ce}" in the eval columns mean "this setting's own model for this seed".
GRID = {
    "bi-inbatch": (["rft.train_biencoder", "--negatives", "none"], "{self}", "base"),
    "bi-hard": (["rft.train_biencoder", "--negatives", "hard"], "{self}", "base"),
    "bi-lora": (["rft.train_biencoder", "--negatives", "hard", "--lora"], "{self}", "base"),
    "loop-hard": (["rft.train_loop", "--epochs", "3"], "{self}", "base"),  # bi-hard, by hand
    "ce": (["rft.train_crossencoder"], "base", "{self}"),
    "bi-hard+ce": (None, "bi-hard", "ce"),  # both fine-tuned models together
    "bi-hard-no-rerank": (None, "bi-hard", "none"),  # does the reranker still add anything?
}


def run(args: list[str]) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def model_path(setting: str, seed: int, kind: str) -> str:
    if setting == "base":
        return {"bi": "sentence-transformers/all-MiniLM-L6-v2",
                "ce": "cross-encoder/ms-marco-MiniLM-L-6-v2"}[kind]
    if setting == "none":
        return "none"
    return str(RUNS / f"{setting}-s{seed}" / "model")


def evaluate(name: str, bi: str, ce: str, seed: int) -> None:
    todo = [s for s in ("val", "test") if not (RUNS / name / f"eval_{s}.json").exists()]
    if todo:
        run(["rft.evaluate", "--name", name, "--bi", model_path(bi, seed, "bi"),
             "--ce", model_path(ce, seed, "ce"), "--split", *todo])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="settings to run (default: all)")
    args = parser.parse_args()

    evaluate("baseline", "base", "base", seed=0)
    evaluate("baseline-no-rerank", "base", "none", seed=0)

    for setting, (train_cmd, bi, ce) in GRID.items():
        if args.only and setting not in args.only:
            continue
        for seed in SEEDS:
            name = f"{setting}-s{seed}"
            # train_log.json is written last, so it marks a FINISHED training run
            if train_cmd and not (RUNS / name / "train_log.json").exists():
                run([*train_cmd, "--name", name, "--seed", str(seed)])
            evaluate(name, setting if bi == "{self}" else bi, setting if ce == "{self}" else ce, seed)


if __name__ == "__main__":
    main()
