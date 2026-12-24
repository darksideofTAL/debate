"""Round-trip a saved Miles checkpoint to the exact Gemma 3 text model on local CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import peft
import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from debate.lora import export_adapter

torch.set_num_threads(16)
root = Path("/input")
step = int((root / "checkpoints/latest_checkpointed_iteration.txt").read_text())
checkpoint = root / "checkpoints" / f"iter_{step:07d}"
print("Rollout", step, "PEFT", peft.__version__, flush=True)
saved = load_file(root / "adapter/adapter_model.safetensors")
with TemporaryDirectory() as folder:
    export_adapter(checkpoint, Path(folder))
    replay = load_file(Path(folder) / "adapter_model.safetensors")
    assert replay.keys() == saved.keys()
    assert len(saved) == 384 and sum(x.numel() for x in saved.values()) == 21233664
    assert all(
        t.isfinite().all() and t.dtype == torch.float32 and torch.equal(t, replay[k])
        for k, t in saved.items()
    )
    assert all(torch.any(t != 0) for k, t in saved.items() if "lora_B" in k)
print(
    "All 384 factors match the separately decoded DCP model. All 192 B matrices changed from zero.",
    flush=True,
)
model = AutoModelForCausalLM.from_pretrained(
    "/model", dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
).eval()
assert model.config.model_type == "gemma3_text"
tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
prompt = (
    Path("/work/mathgrpo/prompt.txt")
    .read_text()
    .replace("{problem}", "What is the positive integer that is one less than 37?")
    .strip()
)
s = tok.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
)
ids = tok(s, add_special_tokens=False, return_tensors="pt").input_ids
with torch.no_grad():
    before = model(ids, logits_to_keep=1, use_cache=False).logits
    adapted = PeftModel.from_pretrained(
        model, root / "adapter", is_trainable=False, local_files_only=True
    ).eval()
    sd = get_peft_model_state_dict(adapted)
    assert sd.keys() == saved.keys() and all(torch.equal(sd[k], v) for k, v in saved.items())
    after = adapted(ids, logits_to_keep=1, use_cache=False).logits
    assert torch.isfinite(after).all() and not torch.equal(before, after)
    with adapted.disable_adapter():
        off = adapted(ids, logits_to_keep=1, use_cache=False).logits
    torch.testing.assert_close(off, before, atol=1e-5, rtol=1e-6)
print(
    "PASS: real Gemma 12B forward, changed logits, restored baseline; maximum absolute logit change",
    float((after - before).abs().max()),
)
