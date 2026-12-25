"""plan_sample_size: checked against numerical integration and against the real stopping rule."""

import numpy as np
import pytest
from scipy import integrate, stats

from bayesian_ab import BayesianABTest, plan_sample_size
from bayesian_ab.planner import _leader_loss


@pytest.mark.parametrize("n, first, second", [
    (100, 10, 14), (100, 14, 10), (500, 0, 1), (5_000, 510, 550), (100_000, 3_000, 3_050),
    (50, 25, 25), (1_000, 100, 300),
])
def test_the_loss_of_the_leader_matches_numerical_integration(n, first, second):
    a, b = np.array([1.0 + first, 1.0 + second]), np.array([1.0 + n - first, 1.0 + n - second])
    picked_second, loss = _leader_loss(a[:1], b[:1], a[1:], b[1:])
    posts = [stats.beta(a[0], b[0]), stats.beta(a[1], b[1])]
    lead, trail = (posts[1], posts[0]) if second > first else (posts[0], posts[1])
    # E[max(trail - lead, 0)], integrated piecewise so quad cannot miss a narrow peak
    cuts = sorted({float(d.ppf(q)) for d in posts for q in (1e-9, 0.01, 0.5, 0.99, 1 - 1e-9)})
    exact = sum(integrate.quad(lambda x: lead.cdf(x) * trail.sf(x), lo, hi, epsabs=1e-14)[0]
                for lo, hi in zip([0.0] + cuts, cuts + [1.0]))
    assert bool(picked_second[0]) == (second > first)
    assert loss[0] == pytest.approx(exact, rel=1e-3, abs=1e-9)


def test_the_plan_agrees_with_running_the_real_test_many_times():
    # The same question answered without the planner: 300 tests driven through the public class.
    rng = np.random.default_rng(5)
    visitors, better = [], []
    for k in range(300):
        t = BayesianABTest(seed=k, n_samples=4_000)
        t.add_variant("A", 0, 0)
        t.add_variant("B", 0, 0)
        for look in range(1, 101):
            t.add_observations("A", int(rng.binomial(250, 0.10)), 250)
            t.add_observations("B", int(rng.binomial(250, 0.12)), 250)
            res = t.decision(threshold=0.001, min_trials=1_000)
            if res["action"] == "stop":
                break
        visitors.append(look * 250)
        better.append(res["leader"] == "B")
    row = plan_sample_size(0.10, 0.20, threshold=0.001, check_every=250, min_trials=1_000,
                           max_trials=25_000, simulations=4_000, seed=1).rows[0]
    assert row["p10"] == 1_000 == np.quantile(visitors, 0.1)
    assert abs(row["median"] - np.median(visitors)) <= 250
    assert abs(row["p90"] - np.quantile(visitors, 0.9)) <= 500
    assert row["picked_better"] == pytest.approx(np.mean(better), abs=0.04)


def test_a_seed_repeats_the_plan_and_a_line_does_not_depend_on_the_others():
    alone = plan_sample_size(0.1, 0.1, simulations=200, seed=3).rows
    again = plan_sample_size(0.1, 0.1, simulations=200, seed=3).rows
    among = plan_sample_size(0.1, [0.0, 0.1, 0.3], simulations=200, seed=3).rows
    other = plan_sample_size(0.1, 0.1, simulations=200, seed=4).rows
    assert alone == again == among[1:2]
    assert alone != other


def test_a_stricter_threshold_and_a_smaller_lift_need_more_visitors():
    def p90(lift, threshold):
        return plan_sample_size(0.1, lift, threshold=threshold, simulations=400, seed=1).rows[0]["p90"]

    assert p90(0.1, 0.0003) > 1.5 * p90(0.1, 0.001)
    assert p90(0.05, 0.0003) > 1.5 * p90(0.2, 0.0003)


def test_tests_that_never_stop_are_reported_not_hidden(capsys):
    plan = plan_sample_size(0.1, [0.0, 0.5], threshold=0.0001, check_every=300, max_trials=1_000,
                            simulations=300, seed=1)
    none, big = plan.rows
    assert plan.settings["max_trials"] == 900  # three looks fit, the last one at 900
    assert none["unfinished"] > 0.5
    assert none["median"] is None and none["p90"] is None
    assert 0 < big["unfinished"] < none["unfinished"]
    text = plan.summary()
    assert capsys.readouterr().out.strip() == text.strip()
    assert ">900" in text and "given up at 900" in text and f"{none['unfinished']:.1%}" in text


def test_when_nothing_stops_there_is_no_pick_to_judge():
    plan = plan_sample_size(0.1, 0.05, threshold=1e-9, max_trials=1_000, simulations=50, seed=1)
    row = plan.rows[0]
    assert row["unfinished"] == 1.0
    assert row["p10"] is row["picked_better"] is row["mean_loss"] is None
    plan.summary()


def test_a_change_that_does_nothing_has_no_better_variant_and_costs_nothing():
    row = plan_sample_size(0.1, 0.0, simulations=200, seed=1).rows[0]
    assert row["picked_better"] is None and row["mean_loss"] == 0.0


def test_a_harmful_change_counts_the_old_version_as_the_better_pick():
    row = plan_sample_size(0.1, -0.1, simulations=300, seed=1).rows[0]
    assert 0.8 < row["picked_better"] < 1  # some tests must pick wrong, or the cost is trivially 0
    assert row["mean_loss"] == pytest.approx((1 - row["picked_better"]) * 0.01)


def test_no_test_stops_before_min_trials():
    row = plan_sample_size(0.1, 1.0, check_every=100, min_trials=950, simulations=100, seed=1).rows[0]
    assert row["p10"] == row["p90"] == 1_000  # first look with at least 950 visitors


def test_the_prior_is_used():
    flat = plan_sample_size(0.1, 0.05, simulations=300, seed=1).rows[0]
    strong = plan_sample_size(0.1, 0.05, simulations=300, seed=1,
                              prior_alpha=2_000, prior_beta=18_000).rows[0]
    assert strong["mean_loss"] != flat["mean_loss"]


@pytest.mark.parametrize("change, message", [
    ({"baseline": 0}, "baseline"), ({"baseline": 1}, "baseline"), ({"baseline": float("nan")}, "baseline"),
    ({"lift": -1}, "outside"), ({"lift": 9}, "outside"), ({"lift": []}, "at least one"),
    ({"lift": [0.1, float("nan")]}, "outside"),
    ({"threshold": 0}, "threshold"), ({"threshold": float("nan")}, "threshold"),
    ({"prior_alpha": 0}, "prior"), ({"prior_beta": -1}, "prior"),
    ({"check_every": 0}, "check_every"), ({"check_every": 1.5}, "check_every"),
    ({"simulations": 0}, "simulations"),
    ({"max_trials": 400}, "max_trials"), ({"min_trials": 200_000}, "max_trials"),
])
def test_impossible_plans_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        plan_sample_size(**{"baseline": 0.1, "lift": 0.1, "simulations": 5, **change})
