"""The mean test against exact results, simulated data and its guard rails."""

import numpy as np
import pytest
from scipy import integrate, stats

from bayesian_ab import BayesianMeanTest


def describe(x):
    return len(x), float(np.mean(x)), float(np.std(x, ddof=1))


def make(seed=1, n=200_000):
    t = BayesianMeanTest(seed=seed, n_samples=n)
    t.add_variant("A", count=40, mean=10.0, sd=3.0)
    t.add_variant("B", count=25, mean=11.0, sd=4.0)
    return t


def test_without_a_prior_the_interval_is_the_classic_t_interval():
    x = np.random.default_rng(5).normal(3, 2, 12)
    t = BayesianMeanTest()
    t.add_variant("A", *describe(x))
    exact = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    assert t.credible_interval("A") == pytest.approx(exact, abs=1e-6)
    assert t.credible_interval("A", method="hdi") == pytest.approx(exact, abs=1e-4)


def test_probability_and_loss_match_numerical_integration():
    t = make()
    pa, pb = t._get_posterior("A"), t._get_posterior("B")
    p_b, _ = integrate.quad(lambda x: pb.pdf(x) * pa.cdf(x), -10, 30, limit=300)
    assert t.probability_of_winning()["B"] == pytest.approx(p_b, abs=0.004)
    assert t.prob_better("B", "A") == pytest.approx(p_b, abs=0.004)
    # loss of choosing B = E[max(A - B, 0)] = integral of P(B < x < A)
    loss_b, _ = integrate.quad(lambda x: pb.cdf(x) * pa.sf(x), -10, 30, limit=300)
    assert t.expected_loss()["B"] == pytest.approx(loss_b, abs=0.003)


def test_batches_give_the_same_posterior_as_all_data_at_once():
    x = np.random.default_rng(1).normal(100, 15, 60)
    whole, parts = BayesianMeanTest(), BayesianMeanTest()
    whole.add_variant("A", *describe(x))
    parts.add_variant("A", *describe(x[:7]))
    parts.add_observations("A", *describe(x[7:59]))
    parts.add_observations("A", 1, x[59], 0)
    for key, value in whole.variants["A"].items():
        assert parts.variants["A"][key] == pytest.approx(value, rel=1e-12)


def test_a_prior_acts_like_observations_seen_before():
    rng = np.random.default_rng(2)
    before, x = rng.normal(5, 2, 20), rng.normal(7, 2, 30)
    n0, m0, s0 = describe(before)
    with_prior = BayesianMeanTest(prior_mean=m0, prior_sd=s0, prior_count=n0)
    with_prior.add_variant("A", *describe(x))
    pooled = BayesianMeanTest()
    pooled.add_variant("A", *describe(np.concatenate([before, x])))
    assert with_prior.credible_interval("A") == pytest.approx(pooled.credible_interval("A"), abs=2e-6)
    # the reported data stay the observed ones, and a second batch does not count the prior twice
    assert with_prior.variants["A"]["count"] == 30
    assert with_prior.variants["A"]["mean"] == pytest.approx(x.mean())
    y = rng.normal(7, 2, 10)
    with_prior.add_observations("A", *describe(y))
    pooled.add_observations("A", *describe(y))
    assert with_prior.credible_interval("A") == pytest.approx(pooled.credible_interval("A"), abs=2e-6)


def test_intervals_cover_the_true_mean_of_simulated_revenue():
    # 5 % of visitors buy, order values are log-normal: mostly zeros and a long tail
    rng = np.random.default_rng(2026)
    true = 0.05 * np.exp(3.5 + 0.8 ** 2 / 2)
    hits, runs, n = 0, 1000, 5000
    for _ in range(runs):
        x = np.where(rng.random(n) < 0.05, rng.lognormal(3.5, 0.8, n), 0.0)
        t = BayesianMeanTest(n_samples=1)
        t.add_variant("A", *describe(x))
        low, high = t.credible_interval("A")
        hits += low < true < high
    assert 0.92 < hits / runs < 0.97


def test_probability_of_winning_is_calibrated_on_simulated_tests():
    # small samples with unequal spread, true means drawn wide: of the tests that say 80 % for the
    # leader, the leader is really better in about 80 %
    rng = np.random.default_rng(11)
    said, right = [], []
    for k in range(1500):
        true = rng.normal(0, 3, 2)
        t = BayesianMeanTest(seed=k, n_samples=2000)
        t.add_variant("A", *describe(rng.normal(true[0], 2, 6)))
        t.add_variant("B", *describe(rng.normal(true[1], 5, 9)))
        p = t.prob_better("B", "A")
        said.append(max(p, 1 - p))
        right.append((p > 0.5) == (true[1] > true[0]))
    assert np.mean(right) == pytest.approx(np.mean(said), abs=0.03)


def test_the_loss_you_accept_holds_when_you_peek():
    # variances and means drawn from the prior: the average regret at the stopping time stays
    # below the threshold, however often you look
    rng = np.random.default_rng(3)
    n0, m0, s0, threshold = 20, 50.0, 10.0, 0.1
    regrets, looks, stopped = [], [], 0
    for k in range(300):
        var = (n0 - 1) * s0 ** 2 / rng.chisquare(n0 - 1, 2)
        true = rng.normal(m0, np.sqrt(var / n0))
        t = BayesianMeanTest(m0, s0, n0, seed=k, n_samples=3000)
        for look in range(1, 41):
            for i, name in enumerate("AB"):
                batch = describe(rng.normal(true[i], np.sqrt(var[i]), 20))
                (t.add_variant if look == 1 else t.add_observations)(name, *batch)
            res = t.decision(threshold=threshold, min_count=20)
            if res["action"] == "stop":
                stopped += 1
                break
        looks.append(look)
        regrets.append(true.max() - true["AB".index(res["leader"])])
    assert stopped > 270 and np.mean(looks) > 4  # it really peeked and really stopped
    assert np.mean(regrets) < threshold


def test_difference_and_lift():
    t = BayesianMeanTest(seed=1)
    t.add_variant("A", 1000, 20.0, 5.0)
    t.add_variant("B", 1000, 22.0, 5.0)
    diff, lift = t.difference("B", "A"), t.lift("B", "A")
    assert diff["mean"] == pytest.approx(2.0, abs=0.01)
    half = 1.96 * 5 * np.sqrt(2 / 1000)
    assert diff["ci"] == pytest.approx((2 - half, 2 + half), abs=0.02)
    assert lift["median"] == pytest.approx(0.1, abs=0.002)
    assert t.difference("A", "B")["prob_positive"] < 0.001


@pytest.mark.parametrize("mean", [0.0, -20.0, 0.4])
def test_no_lift_over_a_baseline_that_may_be_zero(mean):
    t = BayesianMeanTest(seed=1, n_samples=20_000)
    t.add_variant("A", 100, mean, 2.0)
    t.add_variant("B", 100, mean + 5, 2.0)
    with pytest.raises(ValueError, match="difference"):
        t.lift("B", "A")
    assert t.difference("B", "A")["mean"] == pytest.approx(5, abs=0.05)
    text = t.summary()
    assert "Difference vs A: +" in text and "Lift" not in text


def test_lower_is_better_with_a_minus_sign():
    t = BayesianMeanTest(seed=1, n_samples=20_000)
    t.add_variant("old page", 500, -2.4, 0.9)  # seconds to load
    t.add_variant("new page", 500, -1.9, 0.8)
    assert t.decision(threshold=0.05)["leader"] == "new page"


def test_seed_repeats_and_decision_waits_for_observations():
    assert make(seed=7).probability_of_winning() == make(seed=7).probability_of_winning()
    t = BayesianMeanTest(seed=3, n_samples=20_000)
    t.add_variant("A", 10, 10.0, 1.0)
    t.add_variant("B", 200, 20.0, 1.0)
    early = t.decision(threshold=0.1)
    assert early["action"] == "continue" and early["reason"].startswith("A has fewer than 100")
    t.add_observations("A", 90, 10.0, 1.0)
    done = t.decision(threshold=0.1)
    assert done["action"] == "stop" and done["leader"] == "B"


@pytest.mark.parametrize("count, mean, sd", [
    (0, 1, 1), (-5, 1, 1), (10.5, 1, 1), (True, 1, 1), (10, float("nan"), 1), (10, float("inf"), 1),
    (10, 1, -1), (10, 1, float("nan")), (10, 1, True), (1, 1, 2),
])
def test_bad_input_is_rejected_and_changes_nothing(count, mean, sd):
    t = BayesianMeanTest()
    with pytest.raises(ValueError):
        t.add_variant("A", count, mean, sd)
    assert t.variants == {}
    t.add_variant("A", 10, 1.0, 1.0)
    before = dict(t.variants["A"])
    with pytest.raises(ValueError):
        t.add_observations("A", count, mean, sd)
    assert t.variants["A"] == before


def test_too_little_data_and_names_are_explained():
    t = BayesianMeanTest()
    with pytest.raises(ValueError, match="at least 3"):
        t.add_variant("A", 2, 1.0, 1.0)
    with pytest.raises(ValueError, match="all observations are equal"):
        t.add_variant("A", 50, 1.0, 0)
    t.add_variant("A", 3, 1.0, 1.0)
    with pytest.raises(ValueError, match="add_observations"):
        t.add_variant("A", 3, 1.0, 1.0)
    with pytest.raises(KeyError):
        t.add_observations("Z", 3, 1.0, 1.0)
    with pytest.raises(ValueError, match="together"):
        BayesianMeanTest(prior_mean=3)


def test_summary_shows_data_difference_and_winner():
    text = make(n=20_000).summary()
    assert "Mean: 11.0000 (sd 4.0000, 25 observations)" in text
    assert "Difference vs A: +" in text and "Lift vs A: +" in text and "Winner: B" in text
