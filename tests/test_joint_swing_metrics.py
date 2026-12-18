"""Probabilistic metric helpers."""

from ml.joint_swing.evaluate import multiclass_brier_score, multiclass_log_loss


def test_multiclass_brier_perfect_prediction():
    probs = {"HIGH": 1.0, "LOW": 0.0, "NO_EVENT": 0.0}
    assert multiclass_brier_score(probs, "HIGH") == 0.0


def test_multiclass_log_loss_uniform_penalized():
    uniform = {"HIGH": 1 / 3, "LOW": 1 / 3, "NO_EVENT": 1 / 3}
    loss = multiclass_log_loss(uniform, "HIGH")
    assert loss > 1.0