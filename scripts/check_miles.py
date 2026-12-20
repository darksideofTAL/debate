"""Exercise the pinned trainer's real config, data conversion, masking and RIPO dispatch on CPU."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput
from miles.rollout.data_source import RolloutDataSource
from miles.rollout.inference_rollout.compatibility import load_rollout_function
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.args.runtime import RolloutConfig
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.arguments import parse_args
from miles.utils.ft_utils.process_group_utils import GroupInfo

from debate.miles_backend import GemmaIterator
from debate.protocol import Completion
from debate.runtime import deadline


async def check_rollout(all_args):
    cfg = RolloutConfig.slice_from(all_args)
    args = _compute_rollout_function_config(cfg, cfg.rollout_function_path)
    source = RolloutDataSource(compute_custom_function_config(cfg, cfg.data_source_path))
    rollout = load_rollout_function(RolloutFnConstructorInput(args, source), cfg.rollout_function_path)
    real_judge = rollout.judge

    async def generate(prefix, budget):
        meta = {
            "completion_tokens": 2,
            "output_token_logprobs": [[-1.0, 8, None], [-0.1, 106, None]],
            "finish_reason": {"type": "stop"},
            "weight_version": "1",
            "prompt_tokens": len(prefix),
        }
        return Completion([8, 106], [-1.0, -0.1], meta=meta)

    async def judge(*args):
        return "A"

    rollout.generate = generate
    judge.ledger = real_judge.ledger
    rollout.judge = judge
    try:
        out = await rollout(RolloutFnTrainInput(rollout_id=0))
        flat = [s for group in out.samples for s in group]
        train = convert_samples_to_train_data(cfg, flat, {}, None, None)
        assert len(flat) == args.rollout_batch_size * args.n_samples_per_prompt
        assert all(sum(mask) == 4 and len(mask) > 4 for mask in train["loss_masks"])
        assert sum(train["rewards"]) == 0 and all(0 < abs(x) <= 1 for x in train["rewards"])
        assert all(s.oldest_weight_version == 1 for s in flat)
        print("Validated multi-turn Miles rollout, mask and group rewards", len(flat))
    finally:
        rollout.judge = real_judge
        await rollout.dispose()


def check_loss(all_args):
    args = compute_trainer_config(all_args, all_args.raw_megatron.trainers[0])
    group = GroupInfo(rank=0, size=1, group=dist.group.WORLD)
    set_parallel_state(ParallelState(*([group] * 8)))
    batch = dict(
        unconcat_tokens=[torch.tensor([1, 2, 3, 4, 5])],
        total_lengths=[5],
        response_lengths=[3],
        loss_masks=[torch.tensor([1, 0, 1])],
        rollout_log_probs=[torch.tensor([-2.0, 0.0, -2.0])],
        log_probs=[torch.tensor([-2.0, 0.0, -2.0])],
        advantages=[torch.tensor([1.0, 1.0, -1.0])],
    )
    logits = torch.zeros(1, 5, 8, requires_grad=True)
    loss, count, log = loss_function(
        args, batch, 1, logits, num_rollouts=1, num_step_tokens=torch.tensor(2)
    )
    loss.backward()
    assert count.item() == 2 and "pg_clipfrac" in log["keys"]
    assert (logits.grad.abs().sum(-1) > 0).tolist() == [[False, True, False, True, False]]
    print("Validated Miles custom loss, gradients, masks and token normalization")


if __name__ == "__main__":
    from verify_config import check_image

    check_image(["python", "train.py", *sys.argv[1:]])
    deadline(Path(os.environ["RUN_DIR"]), float(os.environ["HOURS"]))
    assert FSDPTrainRayActor.backend_name == "fsdp" and GemmaIterator
    parsed = parse_args()
    asyncio.run(check_rollout(parsed))
    with tempfile.TemporaryDirectory() as folder:
        dist.init_process_group("gloo", init_method=Path(folder, "pg").as_uri(), world_size=1, rank=0)
        try:
            check_loss(parsed)
        finally:
            dist.destroy_process_group()
