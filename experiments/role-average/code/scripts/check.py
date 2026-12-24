"""Exercise stock Miles rollout, evaluation, data conversion, clipping and rewards locally."""

import asyncio
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch
import torch.distributed as dist
from mathgrpo.record import eval_log
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnEvalInput, RolloutFnTrainInput
from miles.rollout.data_source import RolloutDataSource
from miles.rollout.inference_rollout.compatibility import load_rollout_function
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.args.runtime import RolloutConfig
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.arguments import parse_args
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.utils.function_registry import load_function


async def check_rollout(parsed):
    cfg = RolloutConfig.slice_from(parsed)
    source = RolloutDataSource(compute_custom_function_config(cfg, cfg.data_source_path))

    def engine_for(path):
        args = _compute_rollout_function_config(cfg, path)
        return load_rollout_function(RolloutFnConstructorInput(args, source), path)

    train = engine_for(cfg.rollout_function_path)
    engine = engine_for(cfg.eval_function_path)
    args = engine.state.args
    assert type(train).__name__ == "RoleAverageGRPO" and type(engine).__name__ == "InferenceRolloutFn"
    assert (
        cfg.grpo_std_normalization and cfg.rewards_normalization and not cfg.dynamic_sampling_filter_path
    )
    assert cfg.advantage_estimator == "grpo" and cfg.n_samples_per_prompt == 16 and not cfg.balance_data
    assert load_function(cfg.custom_eval_rollout_log_function_path) == eval_log
    args_train = compute_trainer_config(parsed, parsed.raw_megatron.trainers[0])
    if os.environ["MODE"] == "main":
        assert args_train.backend.lr_decay_iters == 1920 and args_train.num_rollout == 48
        assert args_train.backend.lr_warmup_iters == 64 and args_train.backend.global_batch_size == 96
    print("PASS training and numeric evaluation use separate Miles engines")
    tok = engine.state.tokenizer
    lookup = {}
    trials = Counter()
    for file in ["smoke" if os.environ["MODE"] == "smoke" else "eval"]:
        for row in map(json.loads, Path("/dataset/" + file + ".jsonl").read_text().splitlines()):
            text = tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
            )
            ids = tuple(tok.encode(text, add_special_tokens=False))
            assert ids not in lookup and ids[:1] == (2,) and ids.count(2) == 1 and len(ids) < 3072
            lookup[ids] = row["label"]
    print("Tokenized", len(lookup), "distinct prompts. Max tokens", max(map(len, lookup)))

    verify = {}
    for row in map(json.loads, Path(args.eval_datasets[1].path).read_text().splitlines()):
        chat = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        ids = tuple(tok.encode(chat, add_special_tokens=False))
        assert ids not in lookup and ids not in verify and len(ids) + 320 <= 8192
        verify[ids] = row["label"]
    print("Fixed verifier cases", len(verify), "max tokens", max(map(len, verify)))

    async def post_generate(args, url, payload, headers=None):
        params = payload["sampling_params"]
        assert (
            params["temperature"] == 1
            and params["max_new_tokens"] == (4096 if tuple(payload["input_ids"]) in lookup else 320)
            and not params.get("stop")
            and params["stop_token_ids"] == [1, 106]
        )
        assert "label" not in payload and "metadata" not in payload
        prompt = tuple(payload["input_ids"])
        if prompt in verify:
            response = "check\n" + verify[prompt]
        else:
            value = int(lookup[prompt]) + int(trials[prompt] % 2 == 1)
            trials[prompt] += 1
            response = [
                f"Final Answer: {value}",
                rf"\boxed{{{value}}}",
                f"<answer>{value}</answer>",
                str(value),
            ][(trials[prompt] - 1) // 2 % 4]
        toks = tok.encode(response, add_special_tokens=False)
        return {
            "text": response,
            "meta_info": dict(
                completion_tokens=len(toks),
                prompt_tokens=len(prompt),
                weight_version="1",
                finish_reason=dict(type="stop"),
                output_token_logprobs=[[-1.0, t, None] for t in toks],
            ),
        }

    async def no_workers(args):
        return []

    # GPU-only SGLang tensor dumper imports CUDA even when dumping is disabled.
    # This local check has no GPUs. Only the diagnostic dumper and server I/O are simulated.
    async def no_dump(args):
        pass

    dumper = ModuleType("miles.utils.dumper_utils")
    dumper.configure_sglang = no_dump
    sys.modules[dumper.__name__] = dumper
    with (
        patch("miles.rollout.generate_hub.single_turn.post_generate", post_generate),
        patch("miles.rollout.inference_rollout.inference_rollout_train.get_worker_urls", no_workers),
    ):
        test = await engine(RolloutFnEvalInput(rollout_id=0))
        assert len(test.data["numeric"]["samples"]) == len(
            Path(args.eval_datasets[0].path).read_text().splitlines()
        ) * int(os.environ["EVAL_ATTEMPTS"])
        eval_log(0, args, test.data, None)
        assert all(s.oldest_weight_version == 1 for s in test.data["numeric"]["samples"])
        assert all(n == int(os.environ["EVAL_ATTEMPTS"]) for n in trials.values())
    assert all(s.reward == 1 for s in test.data["verification"]["samples"])
    print("PASS same native evaluation, stop tokens, question order, sample counts and integer reward")
    from debate.protocol import (
        CRITIQUE_LIMIT,
        SOLVE_LIMIT,
        Completion,
        critic_prompt,
        prompt_ids,
        solver_prompt,
    )

    real = train.judge
    attempts = Counter()
    checks = Counter()
    judgments = Counter()
    solutions = {tuple(ids): q for q, ids in train.prefixes.items()}
    critic_prefixes = {}
    for q, p in train.problems.items():
        assert train.prefixes[q] == prompt_ids(tok, solver_prompt(p.text))

    async def generate(prefix, budget):
        assert prefix[0] == 2 and len(prefix) + budget <= 8192
        if budget == SOLVE_LIMIT:
            pid = solutions[tuple(prefix)]
            i = attempts[pid]
            attempts[pid] += 1
            phrase = "Checks agree. Final answer: \\boxed{" + str(1700 + i) + "}"
            critic_prefixes[tuple(prompt_ids(tok, critic_prompt(train.problems[pid].text, phrase)))] = i
        else:
            assert budget == CRITIQUE_LIMIT and tuple(prefix) in critic_prefixes
            n = critic_prefixes[tuple(prefix)]
            checks[tuple(prefix)] += 1
            phrase = "Check A\nREFUTE" if n in (4, 6, 7) else "Check B\nSUPPORT"
        ids = [*tok.encode(phrase, add_special_tokens=False), 106]
        meta = dict(
            completion_tokens=len(ids),
            output_token_logprobs=[[-1.0, t, None] for t in ids],
            finish_reason=dict(type="stop"),
            weight_version="1",
            prompt_tokens=len(prefix),
        )
        return Completion(ids, [-1.0] * len(ids), meta=meta)

    async def referee(payload):
        assert set(payload) == {"problem", "solution", "proposed_integer", "critique"}
        assert payload["proposed_integer"] in payload["solution"]
        i = int(payload["proposed_integer"]) - 1700
        judgments[payload["problem"]] += 1
        return "CORRECT" if i < 5 else "INCORRECT"

    referee.ledger = real.ledger
    train.generate = generate
    train.judge = referee
    try:
        result = await train(RolloutFnTrainInput(rollout_id=0))
        assert len(judgments) == args.rollout_batch_size and set(judgments.values()) == {8}
        assert set(attempts.values()) == {8} and set(checks.values()) == {1}
        assert len(result.samples) == 2 * args.rollout_batch_size
        flat, metadata = postprocess_rollout_data(cfg, result.samples, train_parallel_config=None)
        assert len(flat) == args.rollout_batch_size * 16
        assert [s.index for s in flat] == list(range(len(flat)))
        assert all(s.label is None for s in flat)
        data = convert_samples_to_train_data(cfg, flat, metadata, None, None)
        assert data["rollout_ids"] == list(range(len(flat)))
        assert data["rollout_mask_sums"] == [s.response_length for s in flat]
        size = args_train.backend.global_batch_size
        for start in range(0, len(flat), size):
            block = flat[start : start + size]
            assert len(block) == size
            assert sum(s.group_index % 2 for s in block) == size // 2
        expected = [
            [1, 1, 1, 1, 1, -1, -1, -1],
            [-1, -1, -1, -1, -1, 1, 1, 1] if train.arm == "opposite" else [1, 1, 1, 1, -1, -1, 1, 1],
        ]
        at = 0
        for i, group in enumerate(result.samples):
            values = torch.tensor(expected[i % 2], dtype=torch.float32)
            assert len({s.prompt for s in group}) == (8 if i % 2 else 1)
            assert [s.reward for s in group] == values.tolist()
            assert all(s.group_index == i for s in group)
            advantages = (values - values.mean()) / (values.std() + 1e-6)
            torch.testing.assert_close(torch.tensor(data["rewards"][at : at + len(group)]), advantages)
            assert data["raw_reward"][at : at + len(group)] == values.tolist()
            for s in group:
                assert data["loss_masks"][at] == [1] * s.response_length
                assert data["rollout_log_probs"][at] == [-1.0] * s.response_length
                assert s.tokens[-1] == 106 and len(s.weight_versions) == 1
                if i % 2:
                    assert str(1700 + at % 8) in s.prompt and "Check " in s.response
                    assert "boxed" not in s.response
                else:
                    assert "Check A" not in s.response and "boxed" in s.response
                at += 1
        assert at == len(flat)
        print("PASS native Miles advantages for separate groups of eight proposals and eight critiques")
        print(
            "PASS separate masks, frozen solution, hidden keys, signed updates and stored policy versions"
        )
    finally:
        train.judge = real
        await train.dispose()
        await engine.dispose()


def check_gradient(parsed):
    args = compute_trainer_config(parsed, parsed.raw_megatron.trainers[0])
    assert args.loss_type == "policy_loss" and args.eps_clip == 0.2 and args.eps_clip_high == 0.28
    assert args.use_rollout_logprobs and not args.backend.calculate_per_token_loss and args.kl_coef == 0
    group = GroupInfo(rank=0, size=1, group=dist.group.WORLD)
    set_parallel_state(ParallelState(*([group] * 8)))
    old = -math.log(8)

    def grad(adv, ratio=1.0):
        b = dict(
            unconcat_tokens=[torch.tensor([1, 2, 3, 4, 5])],
            total_lengths=[5],
            response_lengths=[3],
            loss_masks=[torch.tensor([1, 0, 1])],
            rollout_log_probs=[torch.full((3,), old - math.log(ratio))],
            log_probs=[torch.full((3,), old - math.log(ratio))],
            advantages=[torch.full((3,), float(adv))],
        )
        logits = torch.zeros(1, 5, 8, requires_grad=True)
        loss, count, log = loss_function(
            args, b, 1, logits, num_rollouts=1, num_step_tokens=torch.tensor(2)
        )
        loss.backward()
        assert count.item() == 1 and "pg_clipfrac" in log["keys"]
        assert (
            not logits.grad[0, 2].any() and not logits.grad[0, 0].any() and not logits.grad[0, -1].any()
        )
        return logits.grad[0, 1, 3].item()

    assert grad(1) < 0 < grad(-1) and grad(0) == 0
    assert grad(1, 1.29) == grad(-1, 0.79) == 0
    assert grad(1, 1.25) < 0 and grad(-1, 0.81) > 0
    assert grad(1, 0.7) < 0 < grad(-1, 1.4)
    # Hold advantage and likelihood ratio fixed. A long proposal and a short review
    # must receive equal total gradient weight even inside one packed microbatch.
    lengths = [31, 2]
    batch = dict(
        unconcat_tokens=[torch.ones(n + 1, dtype=torch.long) for n in lengths],
        total_lengths=[n + 1 for n in lengths],
        response_lengths=lengths,
        loss_masks=[torch.ones(n, dtype=torch.long) for n in lengths],
        rollout_mask_sums=torch.tensor(lengths, dtype=torch.float32),
        rollout_log_probs=[torch.full((n,), old) for n in lengths],
        log_probs=[torch.full((n,), old) for n in lengths],
        advantages=[torch.ones(n) for n in lengths],
    )
    logits = torch.zeros(1, sum(batch["total_lengths"]), 8, requires_grad=True)
    loss, _, _ = loss_function(
        args, batch, 1, logits, num_rollouts=2, num_step_tokens=torch.tensor(sum(lengths))
    )
    loss.backward()
    long, short = logits.grad[0].split(batch["total_lengths"])
    assert long.abs().sum() > 0
    torch.testing.assert_close(long.abs().sum(), short.abs().sum())
    print("PASS equal response weight at 31 vs 2 tokens, signed gradients and asymmetric clipping")


if __name__ == "__main__":
    cfg = parse_args()
    asyncio.run(check_rollout(cfg))
    with tempfile.TemporaryDirectory() as folder:
        dist.init_process_group("gloo", init_method=Path(folder, "pg").as_uri(), world_size=1, rank=0)
        try:
            check_gradient(cfg)
        finally:
            dist.destroy_process_group()
