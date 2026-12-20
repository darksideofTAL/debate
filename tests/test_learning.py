import math

import pytest
import torch
import torch.distributed.checkpoint as dcp

from debate.lora import AdapterState, attach, export_adapter, merged_weights
from debate.ripo import isometric_radius, ripo_tokens


def test_equal_geometric_distance_from_paper():
    p = torch.tensor([0.8, 0.01])
    eps = isometric_radius(p.log(), 0.02)
    torch.testing.assert_close(p * eps.square(), torch.full_like(p, 0.02))
    torch.testing.assert_close(p * (1 + eps), torch.tensor([0.9264911, 0.02414214]))


@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_ripo_matches_scalar_surrogate_and_derivative(advantage):
    for prob in (0.9, 0.25, 0.01, 1e-30):
        for ratio in (0.01, 0.51, 0.7, 1.0, 1.3, 5.0, 100.0):
            if prob * ratio > 1:
                continue
            old = torch.tensor([math.log(prob)], requires_grad=True)
            new = torch.tensor([math.log(prob * ratio)], requires_grad=True)
            adv = torch.tensor([advantage], requires_grad=True)
            loss, clipped = ripo_tokens(new, old, adv)
            eps = math.sqrt(0.05 / prob)
            r = min(10.0, max(0.5, ratio))
            rc = min(1 + eps, max(1 - eps, r))
            expected = -min(advantage * r, advantage * rc)
            assert loss.item() == pytest.approx(expected, rel=1e-5)
            loss.backward()
            saturated = r != ratio or advantage * rc < advantage * r
            assert clipped.item() == float(saturated)
            assert new.grad.item() == pytest.approx(0 if saturated else -r * advantage, rel=1e-5)
            assert adv.grad is old.grad is None


def test_extreme_log_probs_are_safe():
    current = torch.tensor([-1.0, -1000.0, 0.0], requires_grad=True)
    loss, _ = ripo_tokens(
        current, torch.tensor([-1000.0, 0.0, -math.inf]), torch.tensor([1.0, -1.0, 0.0])
    )
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(current.grad).all()
    with pytest.raises(ValueError):
        isometric_radius(current, 0.0)
    with pytest.raises(ValueError):
        ripo_tokens(current[:1], current, current)


def tiny_gemma():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    return Gemma3ForCausalLM(
        Gemma3TextConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=16,
            num_key_value_heads=1,
            intermediate_size=64,
            vocab_size=128,
            layer_types=["sliding_attention", "full_attention"],
        )
    )


def test_gemma_update_serving_and_resume(tmp_path):
    from peft import PeftModel

    torch.manual_seed(12)
    model = tiny_gemma()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    attach(model)
    state = AdapterState(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.003)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 9, 5, 2, 10]])

    def compute_logprobs():
        return (
            model(ids, use_cache=False)
            .logits[:, :-1]
            .log_softmax(-1)
            .gather(-1, ids[:, 1:, None])
            .squeeze(-1)
        )

    old = compute_logprobs().detach()
    adv = torch.tensor([[1.0] * 5, [-1.0] * 5])
    for _ in range(2):
        logp = compute_logprobs()
        loss, _ = ripo_tokens(logp, old, adv)
        mask = torch.tensor([[0, 1, 1, 0, 1], [0, 1, 1, 0, 1]])
        opt.zero_grad()
        ((loss * mask).sum() / mask.sum()).backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        opt.step()
    assert not torch.allclose(old, compute_logprobs())
    assert torch.equal(original["model.embed_tokens.weight"], model.model.embed_tokens.weight)
    expected = model(ids).logits.detach()
    weights = dict(merged_weights(model.state_dict().items()))
    assert weights.keys() == original.keys() - {"lm_head.weight"}
    served = tiny_gemma()
    assert served.load_state_dict(weights, strict=False).missing_keys == ["lm_head.weight"]
    torch.testing.assert_close(expected, served(ids).logits, atol=1e-5, rtol=1e-5)
    dcp.save({"model_state": state}, checkpoint_id=tmp_path / "model", no_dist=True)
    with torch.no_grad():
        for p in params:
            p.zero_()
    assert not torch.equal(model(ids).logits, expected)
    dcp.load({"model_state": state}, checkpoint_id=tmp_path / "model", no_dist=True)
    torch.testing.assert_close(expected, model(ids).logits)
    export_adapter(tmp_path, tmp_path / "portable")
    fresh = tiny_gemma()
    fresh.load_state_dict(original)
    reloaded = PeftModel.from_pretrained(fresh, tmp_path / "portable")
    torch.testing.assert_close(expected, reloaded(ids).logits)


def test_corrupt_factor_order_is_rejected():
    with pytest.raises(ValueError, match="out-of-order"):
        list(merged_weights([("foo.base_layer.weight", torch.ones(1))]))
