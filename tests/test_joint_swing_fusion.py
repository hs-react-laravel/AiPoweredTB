import pytest

from ml.joint_swing.fusion import (
    fuse_event_probability,
    redistribute_structure_probabilities,
    redistribute_swing_probabilities,
)


def test_fuse_event_probability_weighted_average():
    assert fuse_event_probability(0.9, 0.7, classifier_weight=0.5) == pytest.approx(
        0.8
    )


def test_redistribute_preserves_mass():
    fused = redistribute_swing_probabilities(
        p_high=0.72,
        p_low=0.18,
        p_no_event=0.10,
        fused_event=0.88,
    )
    assert fused["HIGH"] == pytest.approx(0.704)
    assert fused["LOW"] == pytest.approx(0.176)
    assert fused["NO_EVENT"] == pytest.approx(0.12)
    assert sum(fused.values()) == pytest.approx(1.0)


def test_structure_redistribution():
    fused = redistribute_structure_probabilities(
        p_hh=0.50,
        p_hl=0.10,
        p_lh=0.12,
        p_ll=0.08,
        p_no_event=0.20,
        fused_event=0.80,
    )
    assert fused["NO_EVENT"] == pytest.approx(0.20)
    assert fused["HH"] + fused["HL"] + fused["LH"] + fused["LL"] == pytest.approx(
        0.80
    )