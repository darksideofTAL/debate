"""Reproducible comparisons on the same held-out problems and the same sampled openings."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from .data import Problem, read_jsonl, write_jsonl
from .evaluation import record, summarize
from .protocol import Match
from .vertex import NoVerdict


async def evaluate_panel(
    data: Path,
    run: Path,
    step: int,
    answer_count: int,
    proof_count: int,
    play_match: Callable[[Problem], Awaitable[Match]],
    solve: Callable[[Problem], Awaitable[str]],
) -> dict:
    prompts = [Problem.from_row(row) for row in read_jsonl(data / "eval.jsonl")]
    keys = {r["id"]: r["answer"] for r in read_jsonl(data / "keys.jsonl") if "answer" in r}
    selected = [p for p in prompts if p.kind == "answers"][:answer_count]
    selected.extend([p for p in prompts if p.kind == "proofs"][:proof_count])
    if min(answer_count, proof_count) < 0 or not selected or len(selected) != answer_count + proof_count:
        raise ValueError("Invalid evaluation panel size")

    # Reuse each independent judge-only answer across all policies. Never pass it into a debate.
    cache = run / "solo.jsonl"
    solo = {r["id"]: r["answer"] for r in read_jsonl(cache)} if cache.exists() else {}
    result = run / "eval" / f"{step:07d}.jsonl"
    pending = run / "progress" / result.name
    prior = read_jsonl(pending) if pending.exists() else []
    done = {r["id"]: r for r in prior}
    missed = []
    workers = asyncio.Semaphore(48)

    async def evaluate_one(problem: Problem):
        async with workers:
            try:
                if problem.kind == "answers" and problem.id not in solo:
                    solo[problem.id] = await solve(problem)
                match = await play_match(problem)
            except NoVerdict:
                # Invalid or blocked decisions are missing observations. Never turn them into ties.
                missed.append({"id": problem.id, "kind": problem.kind})
                return
            done[problem.id] = record(match, gold=keys.get(problem.id), solo_answer=solo.get(problem.id))
            if len(done) % 16 == 0:
                persist()

    def persist():
        write_jsonl(cache, ({"id": k, "answer": v} for k, v in sorted(solo.items())))
        write_jsonl(pending, done.values())

    try:
        await asyncio.gather(*(evaluate_one(p) for p in selected if p.id not in done))
    finally:
        persist()
        write_jsonl(run / "missed" / result.name, missed)
    rows = [done[p.id] for p in selected if p.id in done]
    if len(rows) < 0.9 * len(selected):
        raise NoVerdict("Fewer than 90% of evaluation questions had usable comparisons")
    stats = summarize(rows)
    stats["unjudged"] = len(missed)
    write_jsonl(result, rows)
    pending.unlink()
    return stats
