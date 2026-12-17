from ml.joint_swing.scenarios import magnitude_to_target_price


def test_high_magnitude_maps_upward():
    prices = magnitude_to_target_price(
        current_price=100.0,
        atr=2.0,
        magnitude_atr={
            "q10": 1.0,
            "q25": 2.0,
            "q50": 3.0,
            "q75": 4.0,
            "q90": 5.0,
        },
        swing_family="HIGH",
    )
    assert prices["q10"] == 102.0
    assert prices["q90"] == 110.0


def test_low_magnitude_inverts_quantiles():
    prices = magnitude_to_target_price(
        current_price=100.0,
        atr=2.0,
        magnitude_atr={
            "q10": 1.0,
            "q25": 2.0,
            "q50": 3.0,
            "q75": 4.0,
            "q90": 5.0,
        },
        swing_family="LOW",
    )
    assert prices["q10"] == 90.0
    assert prices["q90"] == 98.0
    assert prices["q10"] < prices["q90"]