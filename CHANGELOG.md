# Changelog

## Unreleased
- **New:** `plan_sample_size()` simulates the stopping rule of `decision()` for expected lifts and says how many visitors a conversion test needs (median and range), how often it picks the better variant and what the pick costs on average. The README now says that this cost can exceed the threshold with the default flat prior.
- **New:** `BayesianMeanTest` for metrics with a mean (revenue per visitor, time on page), from count, mean and standard deviation. Same questions as the other tests plus `difference()` in the unit of the metric; `lift()` is refused when the baseline may be zero or negative.
- **New:** `BayesianCountTest` (Gamma-Poisson) for event counts per exposure: purchases per visitor, errors per request. Same questions answered as for conversion rates, including the stopping rule.
- The shared posterior math moved to one base class; seeded results are unchanged.
- **New:** `decision(threshold, min_trials)`, a stopping rule on expected loss ("threshold of caring"): `stop` or `continue` with the leader, its expected loss and the reason. Tested against a simulation with peeking after every batch. 37 tests.
- **Fix:** `summary()` no longer raises `UnicodeEncodeError` on Windows when the output is redirected (cp1252); the winner line uses `->` instead of a Unicode arrow. 38 tests.
- **Fix:** without matplotlib, `posterior_plot()` now says `pip install matplotlib`. It used to suggest `pip install bayesian-ab-testing[plot]`, but that name on PyPI is a different project, so the hint installed someone else's package. 39 tests.
- **Docs:** the README warns that `bayesian-ab-testing` on PyPI is an unrelated project and shows how to update a Git install without pulling it in.

## 0.2.0
- **New:** `lift()` (relative uplift with credible interval), `prob_better(a, b)`, `credible_interval(..., method="hdi")` (the README promised an HDI, the code only had equal-tailed intervals), `seed=` for reproducible results.
- **New:** `posterior_plot()` returns the Axes and accepts `ax=` and `show=False`, so figures can be saved or embedded.
- **New:** `summary()` shows the lift against the first variant and no longer crashes for a variant with zero trials.
- **Validation:** negative or fractional counts, invalid priors and failed `add_observations` calls (which used to change the data before failing) are rejected. Adding a variant name twice now raises instead of silently overwriting the data. *This can break code that relied on overwriting.*
- matplotlib is optional (`pip install bayesian-ab-testing[plot]`); packaging moved to `pyproject.toml`.
- 33 tests, including checks against exact numerical integration of the Beta posteriors.

## 0.1.0
- First version.
