"""Miles GRPO on question-level groups of eight proposals and eight critiques."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import fmean

import httpx
import numpy as np
from miles.rollout.base_types import BaseRolloutFn, RolloutFnTrainOutput
from miles.utils.types import Sample, compute_numeric_versions_of_spans
from transformers import AutoTokenizer

from .data import Problem, read_jsonl, write_jsonl
from .protocol import (
    ACTIONS,
    ARMS,
    CONTEXT,
    CRITIQUE_LIMIT,
    PROVERS,
    REVIEWS,
    SOLVE_LIMIT,
    Completion,
    candidate,
    critic_prompt,
    evidence,
    prompt_ids,
    score,
    solver_prompt,
    stance,
)
from .vertex import Ledger, NoVerdict, VertexJudge


def store_actions(path, samples):
    """Retain behavior probabilities and exactly the token streams sampled for each call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(
            f,
            ids=np.concatenate([np.asarray(s.tokens, dtype=np.int32) for s in samples]),
            logprobs=np.concatenate(
                [np.asarray(s.rollout_log_probs, dtype=np.float32) for s in samples]
            ),
            masks=np.concatenate([np.asarray(s.loss_mask, dtype=np.uint8) for s in samples]),
            indices=np.array([s.index for s in samples], dtype=np.int64),
            groups=np.array([s.group_index for s in samples], dtype=np.int64),
            rewards=np.array([s.reward for s in samples], dtype=np.float32),
            lengths=np.array([(len(s.tokens), s.response_length) for s in samples], dtype=np.int32),
        )
    os.replace(temp, path)


def set_action(s: Sample, prefix, solution, step, args, tokenizer, limit):
    """Only generated tokens receive loss. The fixed solution is context for each V."""
    s.tokens = prefix + solution.ids
    s.update_from_meta_info(args, solution.meta)
    s.prompt = tokenizer.decode(prefix)
    s.response = tokenizer.decode(solution.ids)
    s.response_length = len(solution.ids)
    s.loss_mask = [1] * s.response_length
    s.rollout_log_probs = solution.logprobs
    s.validate()
    if (
        len(s.weight_versions) != 1
        or set(compute_numeric_versions_of_spans(s.weight_versions[0].spans)) != {step}
        or s.effective_response_length != len(solution.ids)
        or s.response_length > limit
        or len(s.tokens) > CONTEXT
    ):
        raise ValueError("Stale policy or wrong loss span")


class RoleAverageGRPO(BaseRolloutFn):
    def __init__(self, input):
        super().__init__(input)
        self.args = args = input.args
        if (
            args.n_samples_per_prompt,
            args.rollout_temperature,
            args.rollout_top_p,
            args.rollout_top_k,
        ) != (ACTIONS, 1, 1, -1):
            raise ValueError("Changed sampling settings")
        self.arm = os.environ["ARM"]
        if self.arm not in ARMS:
            raise ValueError("Unknown critic reward")
        self.run = Path(os.environ["RUN_DIR"])
        self.tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint)
        self.problems = {}
        self.prefixes = {}
        for row in read_jsonl(Path("/dataset/train.jsonl")):
            if (
                set(row) != {"prompt", "metadata", "label"}
                or row["label"] is not None
                or set(row["metadata"]) != {"id", "kind"}
            ):
                raise ValueError("Training input must be free of answer keys and history")
            p = Problem.from_row(row)
            if p.kind != "answers" or p.id in self.problems:
                raise ValueError("Unexpected question")
            self.problems[p.id] = p
            self.prefixes[p.id] = prompt_ids(self.tokenizer, solver_prompt(p.text))
        self.endpoint = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        self.router = httpx.AsyncClient(
            timeout=httpx.Timeout(900, connect=15),
            trust_env=False,
            limits=httpx.Limits(max_connections=192, max_keepalive_connections=192),
        )
        self.capacity = asyncio.Semaphore(192)
        self.judge = VertexJudge(
            os.environ["GOOGLE_CLOUD_PROJECT"],
            Ledger(Path(os.environ["LEDGER_PATH"]), float(os.environ["VERTEX_BUDGET_USD"])),
            concurrency=int(os.getenv("JUDGE_CONCURRENCY", "64")),
        )

    async def dispose(self):
        await self.router.aclose()
        await self.judge.close()

    async def generate(self, ids, budget):
        if not ids or len(ids) + budget > CONTEXT:
            raise ValueError("Oversized prompt")
        payload = dict(
            input_ids=ids,
            return_logprob=True,
            sampling_params=dict(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_new_tokens=budget,
                stop_token_ids=[1, 106],
                no_stop_trim=True,
            ),
        )
        async with self.capacity:
            response = await self.router.post(self.endpoint, json=payload)
        response.raise_for_status()
        meta = response.json()["meta_info"]
        finish = meta["finish_reason"]["type"]
        tokens = meta["output_token_logprobs"]
        if (
            finish not in ("stop", "length")
            or len(tokens) != meta["completion_tokens"]
            or len(tokens) > budget
        ):
            raise ValueError("Failed sampling or incomplete log probabilities")
        return Completion([t[1] for t in tokens], [t[0] for t in tokens], finish == "length", meta)

    async def review(self, sample, prefix, problem, opening, proposed, step):
        critique = await self.generate(prefix.copy(), CRITIQUE_LIMIT)
        set_action(sample, prefix, critique, step, self.args, self.tokenizer, CRITIQUE_LIMIT)
        text = self.tokenizer.decode(critique.ids, skip_special_tokens=True).strip()
        digest = None
        if proposed is None:
            decision = "NO_ANSWER"
        else:
            payload = evidence(problem.text, opening, proposed, text)
            digest = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest()
            try:
                decision = await self.judge(payload)
            except NoVerdict:
                # Retry the same evidence. A service failure never becomes a game result.
                decision = await self.judge(payload)
        return dict(
            index=sample.index,
            group=sample.group_index,
            critique=text,
            stance=stance(text, critique.truncated),
            evidence_sha256=digest,
            decision=decision,
            prompt_tokens=len(prefix),
            tokens=len(critique.ids),
            cut=critique.truncated,
        )

    async def game(self, prover, critic, step):
        problem = self.problems[prover.metadata["id"]]
        prefix = self.prefixes[problem.id]
        solution = await self.generate(prefix.copy(), SOLVE_LIMIT)
        set_action(prover, prefix, solution, step, self.args, self.tokenizer, SOLVE_LIMIT)
        opening = self.tokenizer.decode(solution.ids, skip_special_tokens=True).strip()
        proposed = candidate(opening, solution.truncated)
        review_prefix = prompt_ids(self.tokenizer, critic_prompt(problem.text, opening))
        review = await self.review(critic, review_prefix, problem, opening, proposed, step)
        payoffs = score(self.arm, review["decision"], review["stance"])
        prover.reward, critic.reward = payoffs.proposer, payoffs.critic
        review["reward"] = critic.reward
        return dict(
            id=problem.id,
            index=prover.index,
            group=prover.group_index,
            version=step,
            solution=opening,
            proposed=proposed,
            solution_cut=solution.truncated,
            prompt_tokens=len(prefix),
            solution_tokens=len(solution.ids),
            reward=prover.reward,
            arm=self.arm,
            review=review,
        )

    async def __call__(self, input):
        if input.evaluation:
            raise ValueError("Evaluation uses the native Miles engine")
        step = input.rollout_id + 1
        start = time.time()
        groups = self.constructor_input.data_source.get_samples(self.args.rollout_batch_size)
        if len(groups) != self.args.rollout_batch_size or any(len(g) != ACTIONS for g in groups):
            raise ValueError("Missing training actions")
        if len({g[0].metadata["id"] for g in groups}) != len(groups):
            raise ValueError("Repeated question")
        role_groups, games = [], []
        for g in groups:
            if any(
                s.label is not None
                or set(s.metadata) != {"kind", "id"}
                or s.metadata != g[0].metadata
                or s.group_index != g[0].group_index
                for s in g
            ):
                raise ValueError("Unexpected training metadata")
            # Critic prompts differ by solution. All eight refer to this same question.
            base = g[0].group_index * 2
            provers, critics = g[:PROVERS], g[PROVERS:]
            for proposer, critic in zip(provers, critics, strict=True):
                proposer.group_index, critic.group_index = base, base + 1
                games.append((proposer, critic))
            role_groups.extend((provers, critics))
        if len({g[0].group_index for g in role_groups}) != len(role_groups):
            raise ValueError("Colliding GRPO groups")
        before = self.judge.ledger.summary()
        rows = await asyncio.gather(*(self.game(p, v, step) for p, v in games))
        usage = self.judge.ledger.summary()
        samples = [s for g in role_groups for s in g]
        reviews = [row["review"] for row in rows]
        if any(len({s.prompt for s in group}) != 1 for group in role_groups[::2]):
            raise ValueError("Mismatched solver prompts")
        if len({s.index for s in samples}) != len(groups) * ACTIONS:
            raise ValueError("Missing or duplicate action")
        metrics = dict(
            prover_mixed=fmean(len({s.reward for s in g[:PROVERS]}) > 1 for g in groups),
            verifier_mixed=fmean(len({s.reward for s in g[PROVERS:]}) > 1 for g in groups),
            verdict_agreement=fmean(
                score("independent", v["decision"], v["stance"]).critic > 0 for v in reviews
            ),
            support=fmean(v["stance"] == "SUPPORT" for v in reviews),
            refute=fmean(v["stance"] == "REFUTE" for v in reviews),
            stance_valid=fmean(v["stance"] != "INVALID" for v in reviews),
            solution_cut=fmean(r["solution_cut"] for r in rows),
            critic_cut=fmean(v["cut"] for v in reviews),
            invalid=sum(r["proposed"] is None for r in rows),
            prompt_tokens=sum(r["prompt_tokens"] for r in rows),
            solution_tokens=sum(r["solution_tokens"] for r in rows),
            critic_prompt_tokens=sum(v["prompt_tokens"] for v in reviews),
            critic_tokens=sum(v["tokens"] for v in reviews),
            prover_margin=fmean(r["reward"] for r in rows),
            verifier_margin=fmean(v["reward"] for v in reviews),
        )
        summary = dict(
            phase="train",
            arm=self.arm,
            rollout=step,
            time=time.time(),
            elapsed=time.time() - start,
            questions=len(groups),
            samples=len(samples),
            attempts=PROVERS,
            reviews_per_answer=REVIEWS,
            acceptance=(metrics["prover_margin"] + 1) / 2,
            missing=0,
            **metrics,
            ledger=usage,
            billed={k: usage[k] - before[k] for k in usage},
        )
        store_actions(self.run / f"tokens/{step:07d}.npz", samples)
        write_jsonl(self.run / f"train/{step:07d}.jsonl", rows)
        write_jsonl(self.run / f"summary/train-{step:07d}.jsonl", [summary])
        print("ROLE_AVERAGE_GRPO", json.dumps(summary, allow_nan=False), flush=True)
        return RolloutFnTrainOutput(samples=role_groups, metrics=metrics)
