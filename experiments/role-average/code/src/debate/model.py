"""Prepare a text-only copy of the official Gemma 3 IT checkpoint for both backends."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from .data import checksum

MODEL = "google/gemma-3-12b-it"
REVISION = "96b6f1eccf38110c56df3a15bffe176da04bfd80"
SHARDS = (
    "4847447e92599833e8dbaa3067cd201c3bb5c052efa91f11ba891e43234f7832",
    "891bd54eed03cba9ee1e705533a02a8217fcc29f356e4a1f53e5fd0d178883ad",
    "7cee411d9d57324e50ce064a192cc5a858276d508611b12fc599e0c9767112e0",
    "8bc75a29a730c9e743cad013feda3b0991a913fafe787c58a1c6e20afad97723",
    "ed14bd4908c98fed9f61e8cd410167e0846de9abd78e0452ab092072e5d9252d",
)


def download(root: Path) -> Path:
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    source = root / "gemma-3-12b-it"
    if not source.exists():
        snapshot = snapshot_download(MODEL, revision=REVISION, max_workers=4)
        source.symlink_to(Path(snapshot).resolve(), target_is_directory=True)
    for file, expected in zip(sorted(source.glob("*.safetensors")), SHARDS, strict=True):
        if checksum(file) != expected:
            raise ValueError(f"Incorrect shard {file} for {MODEL} at {REVISION}")
    return source


def export_text(source: Path, destination: Path) -> Path:
    """Keep the language tower bit for bit. Do not load the vision encoder on each GPU."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig

    if destination.exists():
        if (destination / "revision").read_text().strip() != REVISION:
            raise ValueError(f"Unexpected checkpoint in {destination}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "text"
        cfg = AutoConfig.from_pretrained(source)
        text = cfg.text_config
        if text.model_type != "gemma3_text" or not text.tie_word_embeddings:
            raise ValueError("Expected Gemma 3 with a tied output head")
        text.architectures = ["Gemma3ForCausalLM"]
        text.dtype = "bfloat16"
        text.eos_token_id = cfg.eos_token_id
        text.save_pretrained(folder)
        for name in (
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "chat_template.json",
            "generation_config.json",
        ):
            shutil.copyfile(source / name, folder / name)

        weight_map = {}
        size = 0
        for path in sorted(source.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as f:
                tensors = {
                    k.removeprefix("language_model."): f.get_tensor(k)
                    for k in f.keys()  # noqa: SIM118 - safe_open is not iterable
                    if k.startswith("language_model.model.")
                }
                if not tensors:
                    continue
                weight_map.update(dict.fromkeys(tensors, path.name))
                size += sum(t.nbytes for t in tensors.values())
                save_file(tensors, folder / path.name, metadata={"format": "pt"})
                del tensors
        if len(weight_map) != 13 * text.num_hidden_layers + 2:
            raise ValueError(
                f"Expected 13 tensors/layer plus embedding and norm, found {len(weight_map)}"
            )
        index = {"metadata": {"total_size": size}, "weight_map": weight_map}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        (folder / "revision").write_text(REVISION + "\n")
        os.rename(folder, destination)
    return destination
