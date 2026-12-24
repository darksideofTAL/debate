"""Replay the LoRA merge in BF16 and measure changes surviving rounding, layer by layer."""

import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from debate.lora import TARGETS, merged_weights


@torch.inference_mode()
def check_merge(model, checkpoint):
    torch.set_num_threads(8)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with TemporaryDirectory() as tmp:
        export = Path(tmp) / "state.pt"
        dcp_to_torch_save(checkpoint / "model", export)
        state = torch.load(export, map_location="cpu", weights_only=True)["model_state"]["model"]
    changes = defaultdict(list)
    total = 0
    with ExitStack() as files:
        shards = {
            f: files.enter_context(safe_open(model / f, framework="pt", device="cpu"))
            for f in set(index.values())
        }
        for layer in range(48):
            for target in TARGETS:
                prefix = f"model.layers.{layer}.self_attn.{target}"
                name = prefix + ".weight"
                base = shards[index[name]].get_tensor(name)
                assert base.dtype == torch.bfloat16
                pair = [(prefix + ".base_layer.weight", base)]
                for letter in ["A", "B"]:
                    key = f"{prefix}.lora_{letter}.default.weight"
                    pair.append((key, state[key]))
                [(out_key, merged)] = merged_weights(pair)
                assert out_key == name and merged.dtype == base.dtype and torch.isfinite(merged).all()
                changed = int(torch.count_nonzero(merged != base))
                assert changed > 0
                changes[target].append(changed)
                total += base.numel()
    moved = sum(sum(values) for values in changes.values())
    return dict(
        rollout=int(checkpoint.name.split("_")[-1]),
        projections=sum(map(len, changes.values())),
        bf16_changed=moved,
        bf16_total=total,
        changed_fraction=moved / total,
        changed_by_projection=changes,
    )


if __name__ == "__main__":
    print(json.dumps(check_merge(Path(sys.argv[1]), Path(sys.argv[2]))))
