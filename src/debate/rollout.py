"""Native Miles rollout extension. Keep sampled token IDs and logprobs across both turns."""

from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import time
from pathlib import Path

import httpx
from miles.rollout.base_types import BaseRolloutFn, RolloutFnEvalOutput, RolloutFnTrainOutput
from miles.utils.types import Sample
from transformers import AutoTokenizer

from .data import Problem, write_jsonl
from .evaluation import record
from .panel import evaluate_panel
from .protocol import Completion, Limits, Trajectory, play
from .runtime import pacing_delay
from .vertex import Ledger, NoVerdict, VertexJudge


def populate(sample: Sample, trajectory: Trajectory, reward: float, args, tokenizer) -> None:
    sample.tokens = trajectory.prompt_ids + trajectory.opening.ids
    sample.update_from_meta_info(args, trajectory.opening.meta)
    sample.tokens.extend(trajectory.observation)
    sample.tokens.extend(trajectory.rebuttal.ids)
    sample.update_from_meta_info(args, trajectory.rebuttal.meta)
    if trajectory.opening.truncated:
        sample.status = Sample.Status.TRUNCATED
    sample.prompt = tokenizer.decode(trajectory.prompt_ids)
    sample.loss_mask = trajectory.mask
    sample.response_length = len(sample.loss_mask)
    sample.response = tokenizer.decode(sample.tokens[-sample.response_length :])
    sample.rollout_log_probs = trajectory.logprobs
    sample.reward = reward
    sample.validate()


class DebateRollout(BaseRolloutFn):
    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--debate-project", required=True)
        parser.add_argument("--debate-run", required=True)
        parser.add_argument("--debate-data", required=True)
        parser.add_argument("--debate-vertex-usd", type=float, required=True)
        parser.add_argument("--debate-opening", type=int, default=2048)
        parser.add_argument("--debate-rebuttal", type=int, default=512)
        parser.add_argument("--debate-context", type=int, default=8192)
        parser.add_argument("--debate-eval-answers", type=int, default=32)
        parser.add_argument("--debate-eval-proofs", type=int, default=8)
        parser.add_argument("--debate-audit-answers", type=int, default=0)
        parser.add_argument("--debate-mirror-train", action="store_true")

    def __init__(self, input):
        super().__init__(input)
        args = self.args = input.args
        self.data = Path(args.debate_data)
        self.run = Path(args.debate_run)
        self.limits = Limits(args.debate_opening, args.debate_rebuttal, args.debate_context)
        self.tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint)
        self.judge = VertexJudge(
            args.debate_project,
            Ledger(Path(os.getenv("LEDGER_PATH", self.run / "vertex.sqlite")), args.debate_vertex_usd),
            concurrency=24,
        )
        self.router = httpx.AsyncClient(timeout=httpx.Timeout(900, connect=15), trust_env=False)
        self.endpoint = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        self.capacity = asyncio.Semaphore(96)
        if args.n_samples_per_prompt < 2 or args.n_samples_per_prompt % 2:
            raise ValueError("Use an even number of at least two samples per problem")
        if args.rollout_temperature != 1 or args.rollout_top_p != 1 or args.rollout_top_k not in (-1, 0):
            raise ValueError("RIPO expects unfiltered behavior logprobs at temperature 1")

    async def dispose(self):
        await self.router.aclose()
        await self.judge.close()

    async def generate(self, ids: list[int], budget: int) -> Completion:
        payload = {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": budget,
                "stop_token_ids": [1, 106],
                "no_stop_trim": True,
            },
            "return_logprob": True,
        }
        async with self.capacity:
            response = await self.router.post(self.endpoint, json=payload)
        response.raise_for_status()
        meta = response.json()["meta_info"]
        reason = meta["finish_reason"]["type"]
        if reason not in {"stop", "length"}:
            raise RuntimeError(f"Rollout failed with finish reason {reason}")
        tokens = meta["output_token_logprobs"]
        if len(tokens) != meta["completion_tokens"]:
            raise ValueError("Incomplete behavior logprobs")
        return Completion(
            [tok[1] for tok in tokens], [tok[0] for tok in tokens], reason == "length", meta
        )

    async def __call__(self, input):
        if input.evaluation:
            return await self.evaluate(input.rollout_id)
        args = self.args
        delayed = await self.pace()
        source = self.constructor_input.data_source
        groups = []
        rng = random.Random(args.rollout_seed + input.rollout_id)

        async def pair(left: Sample, right: Sample, swap: bool):
            problem = Problem(left.metadata["id"], left.metadata["kind"], left.prompt)
            match = await play(
                problem,
                self.tokenizer,
                self.generate,
                self.judge,
                self.limits,
                swap=swap,
                mirror=args.debate_mirror_train,
            )
            for sample, side, reward in zip((left, right), match.sides, match.rewards, strict=True):
                populate(sample, side, reward, args, self.tokenizer)
            return record(match)

        step = input.rollout_id + 1
        rows, missed = [], []
        # Replace the entire group when either pair lacks a verdict. All four actions
        # in a GRPO group must originate from one problem with valid rewards.
        for _ in range(3):
            pending = source.get_samples(args.rollout_batch_size - len(groups))
            per_group = args.n_samples_per_prompt // 2
            decisions = await asyncio.gather(
                *(
                    pair(group[i], group[i + 1], rng.choice([True, False]))
                    for group in pending
                    for i in range(0, len(group), 2)
                ),
                return_exceptions=True,
            )
            for index, group in enumerate(pending):
                matches = decisions[index * per_group : (index + 1) * per_group]
                for item in matches:
                    if isinstance(item, BaseException) and not isinstance(item, NoVerdict):
                        raise item
                if any(isinstance(item, NoVerdict) for item in matches):
                    missed.append({"id": group[0].metadata["id"]})
                    continue
                rows.extend(matches)
                groups.append(group)
            if len(groups) == args.rollout_batch_size:
                break
        if missed:
            write_jsonl(self.run / "missed_train" / f"{step:07d}.jsonl", missed)
        if len(groups) != args.rollout_batch_size:
            raise NoVerdict("Could not fill the training batch with valid decisions")
        write_jsonl(self.run / "train" / f"{step:07d}.jsonl", rows)
        metrics = self.judge.ledger.summary()
        metrics["replaced_groups"] = len(missed)
        metrics["pacing_seconds"] = delayed
        metrics["tie_fraction"] = statistics.mean(row["vote"]["margin"] == 0 for row in rows)
        for field in ("opening_truncated", "reply_truncated", "quote_shortened"):
            metrics[field] = statistics.mean(row[field] for row in rows)
        self.log(step, "rollout", metrics)
        return RolloutFnTrainOutput(samples=groups, metrics=metrics)

    async def pace(self) -> float:
        if not self.args.debate_audit_answers:
            return 0.0
        window = json.loads((self.run / "deadline.json").read_text())
        ledger = self.judge.ledger
        delay = pacing_delay(
            window, now=time.time(), spent=ledger.summary()["vertex_usd"], cap=ledger.limit_usd
        )
        if delay <= 0:
            return 0.0
        started = time.monotonic()
        while delay > 0 and not (self.run / "stop").exists():
            await asyncio.sleep(min(10.0, delay))
            delay -= min(10.0, delay)
        return time.monotonic() - started

    async def evaluate(self, rollout_id: int):
        # Miles uses ID zero both for the initial policy and the first training rollout.
        before = rollout_id == 0 and not (self.run / "train" / "0000001.jsonl").exists()
        step = 0 if before else rollout_id + 1
        full = before or (self.run / "final_eval").exists()
        count = self.args.debate_eval_answers
        if full and self.args.debate_audit_answers:
            count = self.args.debate_audit_answers

        async def debate(problem):
            return await play(
                problem, self.tokenizer, self.generate, self.judge, self.limits, evaluate=True
            )

        stats = await evaluate_panel(
            self.data, self.run, step, count, self.args.debate_eval_proofs, debate, self.judge.solve
        )
        self.log(step, "eval", {**stats, **self.judge.ledger.summary()})
        return RolloutFnEvalOutput(data={}, metrics={f"eval/{k}": v for k, v in stats.items()})

    def log(self, step: int, phase: str, metrics: dict) -> None:
        with (self.run / "metrics.jsonl").open("a") as f:
            event = {"step": step, "phase": phase, "time": time.time(), **metrics}
            f.write(json.dumps(event, allow_nan=False) + "\n")
