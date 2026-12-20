"""Local entry points for preparing inputs and inspecting completed Miles updates."""

import argparse
import json
from pathlib import Path

from .compare import compare
from .data import prepare, read_jsonl
from .evaluation import summarize


def resolve_checkpoint(path: Path) -> Path:
    """Follow the Miles completion marker. The highest directory can be an unfinished write."""
    tracker = path / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        step = int(tracker.read_text().strip())
        path = path / f"iter_{step:07d}"
    if not (path / "model" / ".metadata").is_file():
        raise FileNotFoundError(f"No completed DCP model under {path}")
    return path


def report(run: Path) -> dict:
    evaluations = sorted((run / "eval").glob("*.jsonl"))
    if not evaluations:
        raise ValueError(f"No held-out evaluations under {run}")
    return {p.stem: summarize(read_jsonl(p)) for p in evaluations}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="debate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("prepare", help="Verify and prepare the pinned math data and Gemma")
    inputs.add_argument("--data-dir", type=Path, default=Path("data"))
    inputs.add_argument("--model-dir", type=Path, default=Path("models"))
    inputs.add_argument("--data-only", action="store_true")
    summaries = commands.add_parser("report", help="Recompute matched evaluation metrics from a run")
    summaries.add_argument("run", type=Path)
    contrast = commands.add_parser("compare", help="Compare two evaluation files on common questions")
    contrast.add_argument("baseline", type=Path)
    contrast.add_argument("candidate", type=Path)
    inspect = commands.add_parser("status", help="Read run progress from the local filesystem")
    inspect.add_argument("run", type=Path)
    review = commands.add_parser("review", help="Prepare a blinded proof-grading packet")
    review.add_argument("evaluation", type=Path)
    review.add_argument("output", type=Path)
    review.add_argument("--data-dir", type=Path, default=Path("data"))
    score = commands.add_parser("score", help="Summarize an independently graded proof packet")
    score.add_argument("evaluation", type=Path)
    score.add_argument("graded", type=Path)
    export = commands.add_parser("export", help="Export an adapter from a Miles checkpoint")
    export.add_argument("checkpoint", type=Path, help="A checkpoints directory or iter_NNNNNNN")
    export.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        from .model import download, export_text

        result = prepare(args.data_dir)
        if not args.data_only:
            base = download(args.model_dir)
            result["model_path"] = str(export_text(base, args.model_dir / "gemma-3-12b-it-text"))
    elif args.command == "report":
        result = report(args.run)
    elif args.command == "compare":
        result = compare(read_jsonl(args.baseline), read_jsonl(args.candidate))
    elif args.command == "status":
        from .status import status

        result = status(args.run)
    elif args.command == "review":
        from .review import create_packet

        n = create_packet(args.evaluation, args.data_dir, args.output)
        result = {"openings": n, "packet": str(args.output)}
    elif args.command == "score":
        from .review import review_scores

        result = review_scores(args.evaluation, args.graded)
    else:
        from .lora import export_adapter

        checkpoint = resolve_checkpoint(args.checkpoint)
        export_adapter(checkpoint, args.output)
        result = {"checkpoint": str(checkpoint), "adapter": str(args.output)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
