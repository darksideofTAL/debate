"""Riemannian Isometric Policy Optimization, Cai et al., eqs. 11 and 15."""

import math

import torch
from torch import Tensor


def isometric_radius(old_log_probs: Tensor, delta: float) -> Tensor:
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("RIPO delta must be positive and finite")
    # An old-policy probability is a constant, including when the caller keeps a graph.
    p = old_log_probs.detach().float().exp()
    return (delta / p.clamp_min(torch.finfo(torch.float32).tiny)).sqrt()


def ripo_tokens(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    delta: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Return negative per-token surrogate and clip indicators. Miles handles reduction."""
    if not log_probs.shape == old_log_probs.shape == advantages.shape:
        raise ValueError("Current, behavior and advantage tensors must align by token")
    old = old_log_probs.detach().float()
    advantage = advantages.detach().float()
    radius = isometric_radius(old, delta)
    # Sec. 5.1 bounds the importance ratio as a second guard. Clip in log space
    # before exponentiating so even extremely unlikely tokens have finite gradients.
    log_ratio = log_probs.float() - old
    lo, hi = math.log(0.5), math.log(10.0)
    ratio = log_ratio.clamp(lo, hi).exp()
    clipped = ratio.clamp(min=1.0 - radius, max=1.0 + radius)
    objective = ratio * advantage
    bounded = clipped * advantage
    saturated = (log_ratio < lo) | (log_ratio > hi) | (objective > bounded)
    return -torch.minimum(objective, bounded), saturated.float()


def _policy_gradient(*, args, log_probs, old_log_probs, ppo_kl, advantages):
    return ripo_tokens(log_probs, old_log_probs, advantages, getattr(args, "ripo_delta", 0.05))


def miles_loss(args, batch, logits, sum_of_sample_mean):
    """Delegate scoring, masking, DP token normalization and metrics to the Miles trainer."""
    from miles.backends.training_utils.loss.hub.losses import policy_loss_function

    if not args.calculate_per_token_loss or not args.use_rollout_logprobs:
        raise ValueError("RIPO requires token reduction and recorded behavior probabilities")
    if args.advantage_estimator != "grpo" or args.kl_coef or args.use_kl_loss:
        raise ValueError("Expected group-relative advantages without a KL penalty")
    return policy_loss_function(args, batch, logits, sum_of_sample_mean, pg_loss_fn=_policy_gradient)


def _add_arguments(parser):
    parser.add_argument("--ripo-delta", type=float, default=0.05)


miles_loss.add_arguments = _add_arguments
