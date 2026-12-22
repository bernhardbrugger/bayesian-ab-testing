"""The count test against exact numerical results and its guard rails."""

import numpy as np
import pytest
from scipy import integrate, stats

from bayesian_ab import BayesianCountTest


def make(seed=1, n=200_000):
    t = BayesianCountTest(seed=seed, n_samples=n)
    t.add_variant("A", events=200, exposure=1000)
    t.add_variant("B", events=250, exposure=1000)
    return t


def test_probability_of_winning_matches_numerical_integration():
    t = make()
    pa, pb = t._get_posterior("A"), t._get_posterior("B")
    # P(B > A) = integral of pdf_B(x) * cdf_A(x)
    exact, _ = integrate.quad(lambda x: pb.pdf(x) * pa.cdf(x), 0.05, 0.6, limit=200)
    assert t.probability_of_winning()["B"] == pytest.approx(exact, abs=0.003)
    assert t.prob_better("B", "A") == pytest.approx(exact, abs=0.003)


def test_the_posterior_is_the_conjugate_gamma():
    t = make()
    post = t._get_posterior("A")
    assert post.mean() == pytest.approx((1 + 200) / (1 + 1000))
    low, high = t.credible_interval("A")
    assert low == pytest.approx(stats.gamma(201, scale=1 / 1001).ppf(0.025), abs=1e-5)
    assert low < 0.2 < high
    hdi_low, hdi_high = t.credible_interval("A", method="hdi")
    assert hdi_high - hdi_low <= high - low + 1e-9 and hdi_low < low  # shifted toward the skew


def test_expected_loss_lift_and_seed():
    t = make()
    loss = t.expected_loss()
    assert loss["B"] < loss["A"] and loss["B"] < 0.001
    lift = t.lift("B", "A")
    assert lift["median"] == pytest.approx(250 / 200 - 1, abs=0.03)
    assert lift["prob_positive"] > 0.98 and lift["ci"][0] < lift["median"] < lift["ci"][1]
    assert make(seed=7).probability_of_winning() == make(seed=7).probability_of_winning()


def test_observations_accumulate_and_exposure_may_be_fractional():
    t = BayesianCountTest(seed=1)
    t.add_variant("A", events=3, exposure=1.5)  # e.g. hours of traffic
    t.add_observations("A", events=2, exposure=0.5)
    assert t.variants["A"]["events"] == 5 and t.variants["A"]["exposure"] == 2.0
    assert t._get_posterior("A").mean() == pytest.approx((1 + 5) / (1 + 2.0))


@pytest.mark.parametrize("events, exposure", [(-1, 10), (1.5, 10), (1, 0), (1, -2), (1, True), (1, float("inf"))])
def test_bad_input_is_rejected_and_changes_nothing(events, exposure):
    t = BayesianCountTest()
    with pytest.raises(ValueError):
        t.add_variant("A", events, exposure)
    assert t.variants == {}
    t.add_variant("A", 1, 10)
    with pytest.raises(ValueError):
        t.add_observations("A", events, exposure)
    assert t.variants["A"]["events"] == 1 and t.variants["A"]["exposure"] == 10
    with pytest.raises(ValueError, match="add_observations"):
        t.add_variant("A", 1, 10)
    with pytest.raises(KeyError):
        t.add_observations("Z", 1, 1)


def test_decision_waits_for_exposure_then_stops():
    t = BayesianCountTest(seed=3, n_samples=50_000)
    t.add_variant("A", events=2, exposure=20)
    t.add_variant("B", events=8, exposure=20)
    early = t.decision(threshold=0.01, min_exposure=100)
    assert early["action"] == "continue" and "less than 100 exposure" in early["reason"]
    t.add_observations("A", events=100, exposure=980)
    t.add_observations("B", events=300, exposure=980)
    done = t.decision(threshold=0.01, min_exposure=100)
    assert done["action"] == "stop" and done["leader"] == "B"
    with pytest.raises(ValueError):
        t.decision(threshold=0)


def test_summary_names_the_winner_and_the_rates():
    text = make(n=20_000).summary()
    assert "Winner: B" in text and "Rate: 0.2500 (250 events / 1000 exposure)" in text
    with pytest.raises(ValueError, match="at least 2"):
        one = BayesianCountTest()
        one.add_variant("A", 1, 10)
        one.probability_of_winning()


def test_the_loss_you_accept_holds_when_you_peek():
    # true rates drawn from the prior: the average regret at the stopping time stays below the
    # threshold, however often you look
    rng = np.random.default_rng(2026)
    threshold, regrets, looks = 0.02, [], []
    for k in range(100):
        true = rng.gamma(20, 1 / 100, 2)  # mean 0.2
        t = BayesianCountTest(prior_shape=20, prior_rate=100, seed=k, n_samples=4000)
        t.add_variant("A", 0, 1e-9)
        t.add_variant("B", 0, 1e-9)
        for n_looks in range(1, 41):
            for name, rate in zip("AB", true):
                t.add_observations(name, int(rng.poisson(rate * 100)), 100)
            res = t.decision(threshold=threshold, min_exposure=100)
            if res["action"] == "stop":
                break
        looks.append(n_looks)
        regrets.append(true.max() - true[0 if res["leader"] == "A" else 1])
    assert max(looks) <= 40 and np.mean(regrets) < threshold + 0.005
