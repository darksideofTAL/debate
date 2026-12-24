"""Validate saved optimizer, sampler and adapter state in a private, read-only run mount."""

import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def decode(directory):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.pt"
        dcp_to_torch_save(directory, path)
        return torch.load(path, map_location="cpu", weights_only=True)


def validate(base, stage):
    torch.set_num_threads(4)
    if stage not in {"smoke", "main"}:
        raise ValueError(stage)
    per_rollout, batch, warmup = (2, 4, 0) if stage == "smoke" else (4, 24, 64)
    manifest = json.loads(Path("/dataset/manifest.json").read_text())
    size = manifest["train"]["n"]
    previous = {}
    dirs = sorted(base.glob("iter_[0-9]*"))
    assert dirs
    for folder in dirs:
        number = int(folder.name.split("_")[-1])
        step = number * per_rollout
        index = str(number - 1)
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["iteration"] == meta["next_rollout_id"] == number
        assert meta["world_size"] == 4 and meta["rollout_id"] == number - 1
        assert len(list(folder.glob("rng_rank*.pt"))) == 4
        assert int((base / "published_weight_version" / index).read_text()) == number
        sampler = base / "rollout" / index
        assert (sampler / "executor/state.pt").stat().st_size > 0
        state = torch.load(sampler / "data_source/state.pt", map_location="cpu", weights_only=True)
        visits = batch * number
        assert (
            state["epoch_id"] == (visits - 1) // size
            and state["sample_index"] == manifest["actions_per_question"] * visits
        )
        assert state["sample_offset"] == (visits - 1) % size + 1
        assert state["sample_group_index"] == visits

        scheduler = decode(folder / "lr_scheduler")["lr_scheduler_state"]["lr_scheduler"]
        assert scheduler["last_epoch"] == step and scheduler["lr_warmup_steps"] == warmup
        assert scheduler["lr_decay_steps"] == (2 if stage == "smoke" else 1920)
        assert scheduler["lr_decay_style"] == "cosine" and scheduler["max_lr"] == 1.5e-5
        assert scheduler["min_lr"] == 3e-6
        model = decode(folder / "model")["model_state"]["model"]
        optimizer = decode(folder / "optimizer")["optim_state"]["optim"]
        assert model.keys() == optimizer["state"].keys() and len(model) == 384
        assert len(optimizer["param_groups"]) == 1
        assert optimizer["param_groups"][0]["betas"] == (0.9, 0.98)
        assert optimizer["param_groups"][0]["weight_decay"] == 0
        assert sum(t.numel() for t in model.values()) == 21_233_664
        for name, param in model.items():
            assert ".lora_" in name and torch.isfinite(param).all()
            adam = optimizer["state"][name]
            assert float(adam["step"]) == step
            for field in ("exp_avg", "exp_avg_sq"):
                assert adam[field].shape == param.shape and torch.isfinite(adam[field]).all()
            assert (adam["exp_avg_sq"] >= 0).all()
        matrices = {k: t for k, t in model.items() if ".lora_B." in k}
        assert len(matrices) == 192 and all(torch.count_nonzero(t) for t in matrices.values())
        changed = sum(not torch.equal(t, previous[k]) for k, t in matrices.items()) if previous else 192
        assert changed > 0
        norm = math.sqrt(sum(t.double().square().sum().item() for t in matrices.values()))
        print(
            json.dumps(
                dict(
                    rollout=number,
                    optimizer_steps=step,
                    question_visits=visits,
                    epoch=state["epoch_id"] + 1,
                    sample_offset=state["sample_offset"],
                    samples=state["sample_index"],
                    factors=len(model),
                    changed_B_matrices=changed,
                    B_frobenius_norm=norm,
                )
            ),
            flush=True,
        )
        previous = matrices
        del model, optimizer
    marker = base / "latest_checkpointed_iteration.txt"
    if marker.is_file():
        assert int(marker.read_text()) == number


if __name__ == "__main__":
    validate(Path("/input/checkpoints"), sys.argv[1])
