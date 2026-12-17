from ml.joint_swing.consistency import (
    confirmation_after_pivot,
    quantiles_ordered,
    validate_joint_forecast,
)


def test_quantiles_ordered():
    assert quantiles_ordered(
        {
            "q10": 1.0,
            "q25": 2.0,
            "q50": 3.0,
            "q75": 4.0,
            "q90": 5.0,
        }
    )


def test_confirmation_after_pivot():
    pivot = {
        "q10": 10,
        "q25": 12,
        "q50": 15,
        "q75": 18,
        "q90": 20,
    }
    confirmation = {
        "q10": 12,
        "q25": 14,
        "q50": 18,
        "q75": 22,
        "q90": 25,
    }
    assert confirmation_after_pivot(pivot, confirmation)


def test_validate_joint_forecast_ok():
    forecast = {
        "probabilities": {"HIGH": 0.7, "LOW": 0.2, "NO_EVENT": 0.1},
        "structure_probabilities": {
            "HH": 0.5,
            "HL": 0.1,
            "LH": 0.1,
            "LL": 0.1,
            "NO_EVENT": 0.2,
        },
        "primary_scenario": {
            "price_delta_atr": {
                "q10": 1,
                "q50": 2,
                "q90": 3,
            },
            "target_price": {
                "q10": 100,
                "q50": 110,
                "q90": 120,
            },
            "pivot_bars": {
                "q10": 5,
                "q50": 10,
                "q90": 15,
            },
            "confirmation_bars": {
                "q10": 8,
                "q50": 12,
                "q90": 18,
            },
        },
    }
    ok, violations = validate_joint_forecast(forecast)
    assert ok
    assert not violations