"""Train and checkpoint PEFT adapters. Stream ordinary Gemma weights to SGLang."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch import Tensor, nn

RANK = 16
ALPHA = 32
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def config():
    from peft import LoraConfig

    return LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        target_modules=list(TARGETS),
        bias="none",
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )


def attach(model: nn.Module) -> None:
    from peft import inject_adapter_in_model

    if model.config.model_type != "gemma3_text":
        raise ValueError("Use the text checkpoint produced by debate prepare")
    model.requires_grad_(False)
    inject_adapter_in_model(config(), model)
    model.enable_input_require_grads()
    trainable = [k for k, v in model.named_parameters() if v.requires_grad]
    expected = 2 * len(TARGETS) * model.config.num_hidden_layers
    if len(trainable) != expected or any(".lora_" not in k for k in trainable):
        raise RuntimeError(f"Unexpected trainable parameters, expected {expected} LoRA factors")


def merged_weights(weights: Iterable[tuple[str, Tensor]]) -> Iterator[tuple[str, Tensor]]:
    """Combine one projection at a time *after* the FSDP all-gather. Never mutate the actor."""
    iterator = iter(weights)
    for key, weight in iterator:
        if not key.endswith(".base_layer.weight"):
            if ".lora_" in key:
                raise ValueError(f"Unpaired LoRA factor {key}")
            if key != "lm_head.weight":  # Tied embedding, only one copy is served.
                yield key, weight
            continue
        prefix = key.removesuffix(".base_layer.weight")
        key_a, a = next(iterator, ("", None))
        key_b, b = next(iterator, ("", None))
        if (key_a, key_b) != (prefix + ".lora_A.default.weight", prefix + ".lora_B.default.weight"):
            raise ValueError(f"Missing or out-of-order LoRA factors for {prefix}")
        with torch.no_grad():
            merged = torch.addmm(weight.float(), b.float(), a.float(), alpha=ALPHA / RANK)
        yield prefix + ".weight", merged.to(weight.dtype)


class AdapterState:
    """DCP stores only the trainable tensors. Miles separately saves Adam, RNG and dataset state."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        state = {k: v.detach() for k, v in self.model.named_parameters() if v.requires_grad}
        if not state or any(".lora_" not in k for k in state):
            raise ValueError("Refusing to save a non-adapter model")
        return {"model": state}

    def load_state_dict(self, state_dict):
        target = self.state_dict()["model"]
        if target.keys() != state_dict["model"].keys():
            raise ValueError("Checkpoint adapter keys differ from the trainable parameters")
        with torch.no_grad():
            for name, tensor in target.items():
                tensor.copy_(state_dict["model"][name])


def export_adapter(checkpoint: Path, output: Path) -> None:
    """Export an unsharded, PEFT-compatible adapter without loading the frozen 12B weights."""
    import tempfile

    from safetensors.torch import save_file
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "adapter.pt"
        dcp_to_torch_save(checkpoint / "model", path)
        tensors = torch.load(path, weights_only=True, map_location="cpu")["model_state"]["model"]
    if not tensors or any(".lora_" not in k for k in tensors):
        raise ValueError("Expected an adapter checkpoint")
    state = {
        f"base_model.model.{k.replace('.default.', '.')}": v.contiguous() for k, v in tensors.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    save_file(state, output / "adapter_model.safetensors", metadata={"format": "pt"})
    adapter = config()
    adapter.inference_mode = True
    adapter.save_pretrained(output)
