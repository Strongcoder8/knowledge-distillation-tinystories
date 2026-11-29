"""Logit-based knowledge distillation for next-token language modeling.

Models must share vocabulary and token-id mapping. Inputs below are ALREADY shifted
or aligned to the target tokens; if passing full causal-LM logits/labels, apply
logits[:, :-1, :] and labels[:, 1:] in the training loop.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    alpha: float = 0.5,
    temperature: float = 2.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Teacher and student logits must have identical [B,S,V] shapes")
    if student_logits.shape[:-1] != labels.shape:
        raise ValueError("labels must have shape [B,S]")
    mask = labels.ne(ignore_index)
    if not bool(mask.any()):
        raise ValueError("No valid tokens in batch")

    # Compute probabilities in fp32 for improved numerical stability.
    s = student_logits.float()
    t = teacher_logits.detach().float()
    ce = F.cross_entropy(s[mask], labels[mask])
    temp = float(temperature)
    student_log_probs = F.log_softmax(s[mask] / temp, dim=-1)
    teacher_probs = F.softmax(t[mask] / temp, dim=-1)
    kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temp ** 2)
    total = (1.0 - alpha) * ce + alpha * kd
    return total, {"ce": ce.detach(), "kd": kd.detach(), "total": total.detach()}
