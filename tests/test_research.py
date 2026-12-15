"""Walk-forward splits, purge and embargo, costs, baselines, and registries."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest.costs import CostModel, funding_times
from research import (
    FRAMEWORK_NAME,
    FRAMEWORK_VERSION,
    ExperimentRegistry,
    ModelRegistry,
    ResearchError,
    apply_costs,
    baseline_positions,
    chronological_split,
    compare_baselines,
    evaluate,
    funding_events,
    purge_and_embargo,
    purged_walk_forward,
    render_report,
    turnover_cost_rate,
    walk_forward,
    write_report,
)

ZERO = CostModel(spread_bps=0, commission_bps=0, slippage_bps=0, funding_rate=0)
TAKER = CostModel(spread_bps=2, commission_bps=4, slippage_bps=1, funding_rate=0)


def test_walk_forward_rolls_and_expands_without_overlapping_its_own_test():
    rolling = walk_forward(20, train_size=8, test_size=4)
    assert [(split.train_start, split.train_end, split.test_start, split.test_end) for split in rolling] == [
        (0, 8, 8, 12),
        (4, 12, 12, 16),
        (8, 16, 16, 20),
    ]
    expanding = walk_forward(20, train_size=8, test_size=4, expanding=True)
    assert [split.train_start for split in expanding] == [0, 0, 0]
    assert [(split.train_end, split.test_end) for split in expanding] == [(8, 12), (12, 16), (16, 20)]
    stepped = walk_forward(21, train_size=8, test_size=4, step=5, expanding=True)
    assert [(split.train_end, split.test_start, split.test_end) for split in stepped] == [(8, 8, 12), (13, 13, 17)]
    for split in rolling + expanding + stepped:
        assert split.train_end == split.test_start
        assert split.test_end > split.test_start

    with pytest.raises(ResearchError):
        walk_forward(10, train_size=8, test_size=4)
    with pytest.raises(ResearchError):
        walk_forward(20, train_size=True, test_size=4)
    with pytest.raises(ResearchError):
        walk_forward(20, train_size=8, test_size=4, expanding=1)


def test_purge_drops_labels_that_reach_the_next_block_and_embargo_keeps_a_buffer():
    kept, purged, embargoed = purge_and_embargo(np.arange(10), 10, 14, label_horizon=3, embargo=5)
    assert kept.tolist() == [0, 1, 2, 3, 4]
    assert purged.tolist() == [7, 8, 9]
    assert embargoed.tolist() == [5, 6]
    assert np.all(kept + 3 < 10)

    both_sides, overlap, buffer = purge_and_embargo(
        np.array([0, 1, 2, 4, 12, 13, 14]),
        5,
        10,
        label_horizon=2,
        embargo=3,
    )
    assert both_sides.tolist() == [0, 1, 13, 14]
    assert overlap.tolist() == [4]
    assert buffer.tolist() == [2, 12]

    folds = purged_walk_forward(20, train_size=10, test_size=4, label_horizon=3, embargo=5)
    assert folds[0].train.tolist() == [0, 1, 2, 3, 4]
    assert folds[0].purged.tolist() == [7, 8, 9]
    assert folds[0].embargoed.tolist() == [5, 6]
    assert folds[0].test.tolist() == [10, 11, 12, 13]
    assert folds[1].train.tolist() == [4, 5, 6, 7, 8]
    for fold in folds:
        assert np.all(fold.train + 3 < fold.test_start)
        covered = set(fold.train.tolist()) | set(fold.purged.tolist()) | set(fold.embargoed.tolist())
        assert covered == set(range(fold.train_start, fold.train_end))
        assert set(fold.test.tolist()).isdisjoint(covered)

    with pytest.raises(ResearchError):
        purged_walk_forward(20, train_size=4, test_size=4, label_horizon=4, embargo=0)


def test_chronological_split_matches_the_label_boundary_used_by_the_models():
    plain = chronological_split(100, train_fraction=0.70, validation_fraction=0.15, label_horizon=8)
    assert plain.train.tolist() == list(range(62))
    assert plain.purged_train.tolist() == list(range(62, 70))
    assert plain.embargoed_train.size == 0
    assert plain.validation.tolist() == list(range(70, 77))
    assert plain.purged_validation.tolist() == list(range(77, 85))
    assert plain.test.tolist() == list(range(85, 100))
    assert np.all(plain.train + 8 < 70)
    assert np.all(plain.validation + 8 < 85)

    buffered = chronological_split(
        100,
        train_fraction=0.70,
        validation_fraction=0.15,
        label_horizon=8,
        embargo=10,
    )
    assert buffered.embargoed_train.tolist() == [60, 61]
    assert buffered.purged_train.tolist() == list(range(62, 70))
    assert buffered.train.tolist() == list(range(60))
    assert buffered.embargoed_validation.tolist() == [75, 76]
    assert buffered.validation.tolist() == list(range(70, 75))


def test_costs_charge_turnover_and_funding_on_the_candle_clock():
    assert turnover_cost_rate(TAKER) == pytest.approx(0.0006)
    held = apply_costs([1.0, 1.0], [0.01, 0.02], TAKER)
    assert held.traded.tolist() == pytest.approx([1.0, 1.0])
    assert held.trading.tolist() == pytest.approx([0.0006, 0.0006])
    assert held.net.tolist() == pytest.approx([0.0094, 0.0194])

    flipped = apply_costs([1.0, -1.0], [0.0, 0.0], TAKER, flatten=False)
    assert flipped.traded.tolist() == pytest.approx([1.0, 2.0])
    carried = apply_costs([1.0], [0.0], TAKER, prior_position=1.0, flatten=False)
    assert carried.traded.tolist() == pytest.approx([0.0])
    assert carried.net.tolist() == pytest.approx([0.0])

    interval = 8 * 60 * 60 * 1000
    funded = CostModel(spread_bps=0, commission_bps=0, slippage_bps=0, funding_rate=0.0001)
    long = apply_costs([1.0], [0.0], funded, open_time_ms=[0], bar_ms=interval)
    short = apply_costs([-1.0], [0.0], funded, open_time_ms=[0], bar_ms=interval)
    assert long.funding_applied is True
    assert long.net.tolist() == pytest.approx([-0.0001])
    assert short.net.tolist() == pytest.approx([0.0001])

    quiet_open = 60 * 60 * 1000
    assert funding_events([0], interval, funded).tolist() == [1]
    assert funding_events([quiet_open], quiet_open, funded).tolist() == [0]
    assert funding_events([quiet_open], quiet_open, funded).tolist() == [
        len(funding_times(quiet_open, quiet_open + quiet_open, interval))
    ]
    with pytest.raises(ResearchError):
        apply_costs([1.0], [0.0], funded)


def test_metrics_score_hit_rate_drawdown_and_sharpe():
    scored = evaluate([1.0, 0.0, -1.0], [0.02, 0.05, 0.04], ZERO)
    assert scored["hit_rate"] == pytest.approx(0.5)
    assert scored["expectancy"] == pytest.approx(scored["mean_net"])
    assert scored["max_drawdown"] == pytest.approx(-0.04)
    path = evaluate([1.0, 1.0], [0.5, -0.5], ZERO, flatten=False)
    assert path["total_return"] == pytest.approx(1.5 * 0.5 - 1.0)
    assert path["max_drawdown"] == pytest.approx(0.75 / 1.5 - 1.0)
    assert path["sharpe"] == pytest.approx(0.0)
    ratio = evaluate([1.0, 1.0], [0.01, 0.03], ZERO, flatten=False, bars_per_year=4)
    assert ratio["sharpe"] == pytest.approx((0.02 / math.sqrt(0.0002)) * 2)
    assert ratio["annualized"] is True
    assert math.isnan(evaluate([0.0, 0.0], [0.01, -0.01], ZERO)["hit_rate"])


def test_baselines_use_only_closes_known_at_the_decision_bar():
    close = np.array([1.0, 2.0, 3.0, 2.0, 2.0])
    positions = baseline_positions(close, [0, 1, 2, 3, 4], lookback=1)
    assert positions["buy_and_hold"].tolist() == [1, 1, 1, 1, 1]
    assert positions["flat"].tolist() == [0, 0, 0, 0, 0]
    assert positions["momentum"].tolist() == [0, 1, 1, -1, 0]
    assert positions["mean_reversion"].tolist() == [0, -1, -1, 1, 0]

    indices = np.array([1, 2, 3])
    forward = np.array([0.01, 0.01, 0.01])
    table = compare_baselines("fusion", np.ones(3), forward, close, indices, TAKER, lookback=1)
    assert table["name"].tolist() == ["fusion", "buy_and_hold", "flat", "momentum", "mean_reversion"]
    model = table.set_index("name")
    assert model.loc["fusion", "mean_gross"] == pytest.approx(model.loc["buy_and_hold", "mean_gross"])
    assert model.loc["fusion", "mean_gross"] == pytest.approx(0.01)
    assert model.loc["flat", "turnover"] == pytest.approx(0)
    assert model.loc["buy_and_hold", "turnover"] == pytest.approx(2)
    assert model.loc["mean_reversion", "hit_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ResearchError):
        compare_baselines("momentum", np.ones(3), forward, close, indices, TAKER)


def test_registries_append_experiments_and_version_model_artifacts(tmp_path):
    experiments = ExperimentRegistry(tmp_path)
    first = experiments.record(
        name="direction-h4",
        model="gaussian",
        config={"horizon": 4, "band": 0.5},
        metrics={"log_loss": 0.94},
        experiment_id="exp-direction",
        notes="purged prefix",
    )
    assert first.experiment_id == "exp-direction"
    assert first.created_at.endswith("Z")
    assert experiments.get("exp-direction").config == {"horizon": 4, "band": 0.5}
    assert experiments.list()[0].metrics["log_loss"] == pytest.approx(0.94)
    with pytest.raises(ResearchError):
        experiments.record(name="again", model="gaussian", config={}, experiment_id="exp-direction")
    with pytest.raises(ResearchError):
        experiments.record(name="bad", model="gaussian", config={}, metrics={"sharpe": float("nan")})

    artifact = tmp_path / "weights.json"
    artifact.write_text('{"w": 1}\n', encoding="utf-8")
    models = ModelRegistry(tmp_path)
    version = models.register("gaussian", artifact, config={"horizon": 4}, metrics={"log_loss": 0.94}, experiment_id="exp-direction")
    artifact.write_text('{"w": 2}\n', encoding="utf-8")
    second = models.register("gaussian", artifact, config={"horizon": 4})
    assert version.version == "1"
    assert second.version == "2"
    assert models.latest("gaussian").version == "2"
    assert (tmp_path / "models" / "gaussian" / "1" / "weights.json").read_text(encoding="utf-8") == '{"w": 1}\n'
    assert models.get("gaussian", "2").path.endswith("weights.json")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "a.txt").write_text("ok", encoding="utf-8")
    copied = models.register("temporal.cnn", bundle)
    assert copied.version == "1"
    assert (tmp_path / "models" / "temporal.cnn" / "1" / "bundle" / "a.txt").read_text(encoding="utf-8") == "ok"
    with pytest.raises(ResearchError):
        models.latest("missing")
    with pytest.raises(ResearchError):
        models.register("bad name", artifact)


def test_report_records_the_protocol_costs_and_baselines(tmp_path):
    folds = purged_walk_forward(20, train_size=10, test_size=4, label_horizon=3, embargo=5)
    close = np.linspace(100, 110, 20)
    indices = folds[0].test
    forward = np.full(indices.shape, 0.001)
    table = compare_baselines("fusion", np.ones(indices.shape), forward, close, indices, TAKER)
    text = render_report(
        model="fusion",
        metrics=evaluate(np.ones(indices.shape), forward, TAKER),
        costs=TAKER,
        folds=folds,
        baselines=table,
        notes="Milestone check.",
    )
    assert f"{FRAMEWORK_NAME} {FRAMEWORK_VERSION}" in text
    assert "| 0 | 0:5 (5) | 3 | 2 | 10:14 (4) |" in text
    assert "Commission 4 bps, spread 2 bps, slippage 1 bps." in text
    assert "Funding is recorded as not applied on this evaluation." in text
    assert "| fusion |" in text
    assert "| buy_and_hold |" in text
    path = write_report(tmp_path / "reports" / "fusion.md", text)
    assert path.read_text(encoding="utf-8") == text
    assert isinstance(table, pd.DataFrame)
