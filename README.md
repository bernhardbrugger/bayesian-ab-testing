# Bayesian A/B Testing

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A lightweight Python toolkit for Bayesian A/B testing — visualize posteriors, compute credible intervals, and make decisions with probability, not p-values.

## Why Bayesian?

| Frequentist | Bayesian |
|---|---|
| p-values are confusing and often misinterpreted | Get direct probability: "B is 95% likely to be better than A" |
| Classic tests need a fixed sample size and punish peeking | The posterior is valid at any time; for stopping rules look at expected loss, not just P(best) |
| Binary reject/fail-to-reject | Rich posterior distributions show full uncertainty |
| No intuitive effect size communication | Credible intervals are what people *think* confidence intervals are |

## Quick Start

```python
from bayesian_ab import BayesianABTest

# Create test (seed makes the Monte Carlo results reproducible)
test = BayesianABTest(seed=42)

# Add variants with observed data
test.add_variant("Control", successes=120, trials=1000)
test.add_variant("Variant B", successes=145, trials=1000)

# Who's winning?
print(test.probability_of_winning())
# {'Control': 0.04914, 'Variant B': 0.95086}

# Credible intervals
print(test.credible_interval("Variant B"))
# (0.124556, 0.1682)

# Full summary
test.summary()

# Relative uplift of B over Control, with uncertainty
print(test.lift("Variant B", "Control"))
# {'mean': 0.215, 'median': 0.207, 'ci': (-0.035, 0.514), 'prob_positive': 0.95}  (rounded)

# Visualize posteriors
test.posterior_plot()
```

## Features

- 🎯 **Probability of winning** — Monte Carlo simulation for variant comparison
- 📊 **Posterior visualization** — Plot Beta distributions for each variant
- 📏 **Credible intervals** — equal-tailed (default) or highest density (`method="hdi"`)
- 📉 **Expected loss** — what you give up, on average, if you pick the wrong variant
- 🛑 **Stopping rule** — `decision()` says stop or continue from a threshold of caring
- 🗓️ **Sample size planner** — `plan_sample_size()` simulates how many visitors the stopping rule will need
- 🔄 **Incremental updates** — Add observations over time
- 📋 **Summary reports** — Human-readable test summaries
- 🧮 **Lift estimation** — relative uplift over a baseline with a credible interval
- 🔢 **Count metrics** — `BayesianCountTest` for events per exposure (Gamma-Poisson)
- 💶 **Metrics with a mean** — `BayesianMeanTest` for revenue per visitor or time on page, from count, mean and standard deviation (Student t)
- 🎲 **Reproducible** — pass `seed=` for identical results on every run

## Installation

```bash
pip install "git+https://github.com/bernhardbrugger/bayesian-ab-testing.git"
pip install matplotlib   # only needed for posterior_plot
```

This package is not on PyPI. The name `bayesian-ab-testing` on PyPI belongs to an unrelated project, so `pip install bayesian-ab-testing` (or `pip install -U bayesian-ab-testing` after a Git install) installs that project instead. To update, rerun the Git command above with `--upgrade`.

Or from a clone:

```bash
git clone https://github.com/bernhardbrugger/bayesian-ab-testing.git
cd bayesian-ab-testing
pip install -e ".[dev]"   # includes matplotlib and pytest
```

## Usage

### Basic Conversion Test

```python
from bayesian_ab import BayesianABTest

test = BayesianABTest()
test.add_variant("Homepage A", successes=510, trials=5000)
test.add_variant("Homepage B", successes=550, trials=5000)

# Probability each variant is the best
probs = test.probability_of_winning()
print(f"P(B is better) = {probs['Homepage B']:.1%}")

# Per-variant 95% credible intervals, P(best), expected loss and lift vs. the first variant
test.summary()
```

### Posterior Visualization

```python
ax = test.posterior_plot(figsize=(10, 6), show=False)   # returns the matplotlib Axes
ax.figure.savefig("posteriors.png", dpi=150)
# Overlaid Beta distribution curves for each variant with shaded credible intervals
```

### Decisions

```python
test.prob_better("Homepage B", "Homepage A")        # P(B > A)
test.expected_loss()                                # average rate you lose by choosing each variant
test.lift("Homepage B", "Homepage A")               # {"mean", "median", "ci", "prob_positive"}
test.credible_interval("Homepage B", method="hdi")  # shortest 95 % interval
```

### When to stop

Decide in advance how much a wrong pick may cost you (the "threshold of caring", in absolute conversion rate) and let the test tell you when it is below that:

```python
test.decision(threshold=0.001, min_trials=500)
# {'action': 'stop', 'leader': 'Homepage B', 'expected_loss': 0.00029, 'threshold': 0.001,
#  'reason': 'expected loss of Homepage B is 0.00029, below the threshold 0.001'}  (seed 42)
```

The rule bounds the loss you accept even when you look every day: in a simulation with a prior that matches the data, the average regret at the stopping time stays below the threshold (see `test_the_loss_you_accept_holds_even_when_you_peek_after_every_batch`). That is a statement about loss, not about error rates: with a wrong prior, a tiny `min_trials` or a threshold that is too generous you can still stop on a lucky streak. Pick the threshold from costs, not from the data.

### How many visitors will it take?

Before the test starts, `plan_sample_size()` simulates it: many invented tests with the rates you expect, each stopped by the same rule as `decision()`. Give several lifts, because the true one is what you do not know; 0 is "the change does nothing".

```python
from bayesian_ab import plan_sample_size

plan = plan_sample_size(baseline=0.10, lift=[0, 0.02, 0.05, 0.10, 0.20],
                        threshold=0.0005, check_every=1000, seed=42)
plan.summary()
```

```
Visitors per variant until the test stops (baseline 10.00%, threshold 0.0005)
1,000 simulated tests per line, a look every 1,000 visitors per variant, given up at 100,000

true lift  half stop by  8 in 10 stop between  still open  better picked  avg. cost
    +0.0%         5,000        1,000 - 19,000        0.0%              -    0.00000
    +2.0%         5,000        1,000 - 17,000        0.0%          69.1%    0.00062
    +5.0%         4,000        1,000 - 12,000        0.0%          87.3%    0.00064
   +10.0%         3,000         1,000 - 7,000        0.0%          96.8%    0.00032
   +20.0%         1,000         1,000 - 3,000        0.0%          99.6%    0.00008

better picked: share of the stopped tests that chose the truly better variant.
avg. cost: conversion rate given up by the pick, averaged over the stopped tests.
```

- Plan with the upper end of the range, not the middle: one test in ten takes longer than that.
- `check_every` is the visitors per variant between two looks, for example one day of traffic. `plan.rows` has the numbers as dicts; a value the tests did not reach by `max_trials` is `None` there and `>100,000` in the table.
- **The average cost can be above the threshold**, as in the +2 % and +5 % lines. The bound from "When to stop" is an average over all rates your prior allows, and the default flat prior expects far bigger differences than most changes make. A higher `min_trials` helps: with `min_trials=5000` the cost of the +5 % line fell from 0.00066 to 0.00041, while half of the tests then took 6,000 visitors instead of 4,000 (10,000 simulations each).
- With 1,000 simulated tests a share is off by up to 3 percentage points; raise `simulations` for more.
- Two variants, conversion rates only, and the plan is as good as the baseline you put in.

### Count metrics

For things that happen any number of times (purchases per visitor, messages per user, errors per thousand requests) use `BayesianCountTest`. You give events and exposure (visitors, users, requests):

```python
from bayesian_ab import BayesianCountTest

test = BayesianCountTest(seed=42)
test.add_variant("Old checkout", events=410, exposure=5000)   # purchases, visitors
test.add_variant("New checkout", events=468, exposure=5000)

test.probability_of_winning()
# {'Old checkout': 0.02549, 'New checkout': 0.97451}
test.credible_interval("New checkout")          # events per visitor
# (0.085485, 0.102456)
test.lift("New checkout", "Old checkout")["median"]
# 0.141...
test.decision(threshold=0.001, min_exposure=2000)["action"]
# 'stop'
```

It uses a Gamma-Poisson model, which assumes events arrive independently at a constant rate. If a few users produce most events, the real uncertainty is larger than reported.

### Metrics with a mean

For numbers that vary per visitor (revenue per visitor, time on page) use `BayesianMeanTest`. It needs three numbers per variant, which any analytics tool or SQL query gives you: count, mean and sample standard deviation (`numpy.std(x, ddof=1)`, `STDEV.S` in Excel). For revenue per visitor, count every visitor, also those who bought nothing.

```python
from bayesian_ab import BayesianMeanTest

test = BayesianMeanTest(seed=42)
test.add_variant("Old shop", count=8000, mean=2.31, sd=14.2)   # euros per visitor
test.add_variant("New shop", count=8000, mean=2.84, sd=15.9)

test.probability_of_winning()
# {'Old shop': 0.01302, 'New shop': 0.98698}
test.difference("New shop", "Old shop")
# {'mean': 0.53, 'median': 0.53, 'ci': (0.064, 0.999), 'prob_positive': 0.987}  (rounded)
test.lift("New shop", "Old shop")["median"]
# 0.229...
test.decision(threshold=0.05)["action"]   # threshold in euros per visitor
# 'stop'
```

- `add_observations(name, count, mean, sd)` adds a batch described by its own three numbers; the result is the same as with all data at once.
- `lift()` raises an error if the baseline mean is not clearly above zero, because a percentage of almost nothing means nothing. `difference()` always works.
- Lower is better (load time)? Enter the means with a minus sign and use `difference()`.
- What you knew before goes in as earlier observations: `BayesianMeanTest(prior_mean=2.5, prior_sd=15, prior_count=200)`. Without it the prior is flat, and the interval equals the classic t interval.

Do not trust it with few visitors when the data are very uneven. In a simulated shop where 5 % of visitors buy and order values have a long tail, the 95 % interval contained the true mean in 82 % of runs with 100 visitors per variant, 93 % with 1,000 and 95 % with 10,000 (2,000 runs each).

### Incremental Updates

```python
test = BayesianABTest(prior_alpha=1, prior_beta=1)  # Uniform prior
test.add_variant("A", successes=50, trials=500)
test.add_variant("B", successes=60, trials=500)

# Day 2: more data comes in
test.add_observations("A", successes=45, trials=500)
test.add_observations("B", successes=58, trials=500)

test.summary()
```

## Mathematical Background

### Beta-Binomial Model

For conversion rate testing, we model the conversion rate θ of each variant as a Beta distribution:

**Prior:** θ ~ Beta(α₀, β₀)

With a uniform prior, α₀ = β₀ = 1 (all rates equally likely).

**Likelihood:** Given s successes in n trials: X ~ Binomial(n, θ)

**Posterior:** θ | data ~ Beta(α₀ + s, β₀ + n - s)

The conjugacy of Beta-Binomial gives us an analytical posterior — no MCMC needed.

### Means

For a metric with a mean, the variance is unknown too. With the usual flat prior p(μ, σ²) ∝ 1/σ², n observations with mean x̄ and standard deviation s give

**Posterior:** μ | data ~ x̄ + (s / √n) · t with n − 1 degrees of freedom

A prior is treated as n₀ earlier observations and pooled with the data. The variants may have different variances.

### Probability of Winning

To compute P(B > A), we draw N samples from each posterior and count:

P(B > A) ≈ (1/N) Σ 𝟙[θ_B⁽ⁱ⁾ > θ_A⁽ⁱ⁾]

With N = 100,000 samples, this gives precise estimates.

### Credible Intervals

By default the **Equal-Tailed Interval (ETI)**: the Beta posterior's PPF (percent point function) at α/2 and 1 - α/2. With `method="hdi"` you get the **Highest Density Interval**, the shortest interval with the same probability mass. For symmetric posteriors both agree; for skewed ones (small counts, rates near 0) the HDI is shorter. It is not defined for U-shaped posteriors (both Beta parameters ≤ 1).

### Lift

Relative uplift is (θ_variant − θ_baseline) / θ_baseline, computed per Monte Carlo draw from both posteriors, so its credible interval reflects the uncertainty of both rates.

### Limits

Binary conversion metrics (Beta-Binomial), event counts (Gamma-Poisson) and means (Student t, which relies on the average being roughly normal; see the coverage numbers above). No multi-armed-bandit allocation. P(best) and the intervals are Monte Carlo estimates (error ≈ 1/√N), so set `seed=` when you need stable numbers in a report.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests compare the Monte Carlo results with exact numerical integration of the posteriors. CI runs the tests on Linux and Windows (`.github/workflows/ci.yml`).

## Contributing

Contributions welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup and test commands, what a useful bug report contains and what a pull request needs.

## License

MIT License — see [LICENSE](LICENSE) for details.
