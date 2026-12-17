from ml.joint_swing.structure_intelligence import (
    family_probabilities_from_structure,
    price_implied_high_structure,
    price_implied_low_structure,
    reconcile_structure_probabilities,
    select_primary_outcome,
)


def test_select_primary_outcome_includes_no_event():
    outcome = select_primary_outcome(
        {"HIGH": 0.1, "LOW": 0.2, "NO_EVENT": 0.7}
    )
    assert outcome == "NO_EVENT"


def test_price_implied_high_structure():
    target = {
        "q10": 101.0,
        "q25": 102.0,
        "q50": 103.0,
        "q75": 104.0,
        "q90": 105.0,
    }
    p_hh, p_lh = price_implied_high_structure(target, 100.0)
    assert p_hh == 1.0
    assert p_lh == 0.0


def test_reconcile_structure_downweights_inconsistent_hh():
    fused = {
        "HH": 0.5,
        "HL": 0.1,
        "LH": 0.1,
        "LL": 0.1,
        "NO_EVENT": 0.2,
    }
    levels = {"last_confirmed_high": 200.0, "last_confirmed_low": 50.0}
    target_high = {
        "q10": 101.0,
        "q25": 102.0,
        "q50": 103.0,
        "q75": 104.0,
        "q90": 105.0,
    }
    target_low = {
        "q10": 40.0,
        "q25": 42.0,
        "q50": 45.0,
        "q75": 47.0,
        "q90": 49.0,
    }
    reconciled = reconcile_structure_probabilities(
        fused,
        target_price_high=target_high,
        target_price_low=target_low,
        levels=levels,
    )
    assert reconciled["HH"] < fused["HH"]
    families = family_probabilities_from_structure(reconciled)
    assert abs(sum(families.values()) - 1.0) < 1e-6