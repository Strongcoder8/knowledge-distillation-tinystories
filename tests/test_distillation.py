import torch
import pytest
from src.distillation import distillation_loss


def test_gradients_student_only():
    torch.manual_seed(7)
    student = torch.randn(2, 4, 11, requires_grad=True)
    teacher = torch.randn(2, 4, 11, requires_grad=True)
    labels = torch.randint(0, 11, (2, 4))
    labels[0, -1] = -100
    loss, parts = distillation_loss(student, teacher, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None
    assert all(torch.isfinite(x) for x in parts.values())


def test_kd_zero_for_identical_distributions():
    torch.manual_seed(1)
    logits = torch.randn(2, 3, 13)
    labels = torch.randint(0, 13, (2, 3))
    _, parts = distillation_loss(logits, logits, labels, alpha=1.0)
    assert abs(parts['kd'].item()) < 1e-5


def test_invalid_temperature():
    x = torch.zeros(1, 2, 5)
    y = torch.zeros(1, 2, dtype=torch.long)
    with pytest.raises(ValueError):
        distillation_loss(x, x, y, temperature=0.0)
