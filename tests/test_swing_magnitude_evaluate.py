
import numpy as np
import pytest

from ml.swing_magnitude.evaluate import (
    event_balanced_mean,
    calculate_skill,
    pinball_losses,
)


def test_event_balanced_mean():

    values = np.array(
        [1.0, 1.0, 1.0, 9.0]
    )

    event_ids = np.array(
        [100, 100, 100, 200]
    )

    ordinary_mean = values.mean()

    balanced_mean = event_balanced_mean(
        values,
        event_ids,
    )

    assert ordinary_mean == pytest.approx(
        3.0
    )

    assert balanced_mean == pytest.approx(
        5.0
    )


def test_perfect_prediction():

    y = np.array([5.0, 10.0])

    predictions = np.array([
        [5.0, 5.0, 5.0, 5.0, 5.0],
        [10.0, 10.0, 10.0, 10.0, 10.0],
    ])

    losses = pinball_losses(
        y,
        predictions,
    )

    assert np.allclose(
        losses,
        0.0,
    )


def test_positive_skill():

    assert calculate_skill(
        0.5, 1.0
    ) == pytest.approx(0.5)


def test_negative_skill():

    assert calculate_skill(
        1.5, 1.0
    ) == pytest.approx(-0.5)


def test_zero_baseline():

    assert calculate_skill(
        0.5, 0.0
    ) is None
