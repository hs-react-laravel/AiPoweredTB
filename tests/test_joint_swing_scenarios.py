from ml.joint_swing.scenarios import signed_price_delta_to_target_price


def test_signed_positive_delta_maps_upward():
    prices = signed_price_delta_to_target_price(
        current_price=100.0,
        atr=2.0,
        price_delta_atr={
            "q10": 1.0,
            "q25": 2.0,
            "q50": 3.0,
            "q75": 4.0,
            "q90": 5.0,
        },
    )
    assert prices["q10"] == 102.0
    assert prices["q90"] == 110.0


def test_signed_negative_delta_maps_downward():
    prices = signed_price_delta_to_target_price(
        current_price=100.0,
        atr=2.0,
        price_delta_atr={
            "q10": -5.0,
            "q25": -4.0,
            "q50": -3.0,
            "q75": -2.0,
            "q90": -1.0,
        },
    )
    assert prices["q10"] == 90.0
    assert prices["q90"] == 98.0
    assert prices["q10"] < prices["q90"]