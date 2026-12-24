"""Bayesian comparison of metrics with a mean (normal model with unknown variance).

For numbers that vary per visitor or user: revenue per visitor, time on page, basket value. Each
variant is described by three numbers: how many observations, their mean and their standard
deviation.
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

from ._base import _check_count, _Posteriors


def _check_number(value, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _check_summary(count, mean, sd) -> Tuple[int, float, float]:
    """Validate count, mean and sample standard deviation; return count, mean, sum of squares."""
    count = _check_count(count, "count")
    if count < 1:
        raise ValueError("count must be >= 1")
    mean = _check_number(mean, "mean")
    sd = _check_number(sd, "sd")
    if sd < 0:
        raise ValueError(f"sd must be >= 0, got {sd!r}")
    if count == 1 and sd != 0:
        raise ValueError("a single observation has no standard deviation; pass sd=0")
    return count, mean, (count - 1) * sd ** 2


def _merge(a: Tuple[int, float, float], b: Tuple[int, float, float]) -> Tuple[int, float, float]:
    """Count, mean and sum of squared deviations of two groups of observations put together."""
    count = a[0] + b[0]
    delta = b[1] - a[1]
    return (count, a[1] + delta * b[0] / count,
            a[2] + b[2] + delta ** 2 * a[0] * b[0] / count)


class BayesianMeanTest(_Posteriors):
    """Bayesian test for means, from the count, mean and standard deviation of each variant.

    Higher counts as better. For a metric where lower is better (load time, handling time) enter
    the means with a minus sign.

    Parameters
    ----------
    prior_mean, prior_sd, prior_count : float, float, int, optional
        What you knew before the test, as if you had already seen ``prior_count`` observations with
        this mean and standard deviation in every variant. Give all three or none. Without them
        the prior is flat and has no scale, so it works for cents and for hours alike.
    n_samples : int
        Number of Monte Carlo samples.
    seed : int, optional
        Seed for reproducible results.

    Notes
    -----
    The posterior of each mean is a Student t distribution. That is exact for normal data and a
    good approximation for other data once the count is large enough for the average to be roughly
    normal. Revenue with many zeros and a few big orders needs thousands of visitors per variant.
    """

    def __init__(self, prior_mean: Optional[float] = None, prior_sd: Optional[float] = None,
                 prior_count: Optional[int] = None, n_samples: int = 100_000,
                 seed: Optional[int] = None):
        given = [p is not None for p in (prior_mean, prior_sd, prior_count)]
        if any(given) and not all(given):
            raise ValueError("give prior_mean, prior_sd and prior_count together, or none of them")
        self._prior = _check_summary(prior_count, prior_mean, prior_sd) if all(given) else None
        self._init_common(n_samples, seed)

    # ------------------------------------------------------------------ data

    def add_variant(self, name: str, count: int, mean: float, sd: float) -> None:
        """Add a variant: ``count`` observations with this ``mean`` and sample standard deviation
        ``sd`` (divided by n - 1: ``numpy.std(x, ddof=1)``, ``STDEV.S`` in Excel).

        Needs at least 3 observations that are not all equal (a prior counts towards both).
        """
        data = _check_summary(count, mean, sd)
        if name in self.variants:
            raise ValueError(f"Variant '{name}' already exists. Use add_observations to add data.")
        self.variants[name] = self._updated(data)

    def add_observations(self, name: str, count: int, mean: float, sd: float) -> None:
        """Add another batch, described by its own count, mean and standard deviation."""
        if name not in self.variants:
            raise KeyError(f"Variant '{name}' not found. Use add_variant first.")
        v = self.variants[name]
        batch = _check_summary(count, mean, sd)
        self.variants[name] = self._updated(_merge((v["count"], v["mean"], v["squares"]), batch))

    def _updated(self, data: Tuple[int, float, float]) -> Dict[str, float]:
        """The stored state of a variant: its data and its Student t posterior."""
        n, center, squares = data if self._prior is None else _merge(self._prior, data)
        if n < 3:  # with 2, the posterior mean and the expected loss do not exist
            raise ValueError("a variant needs at least 3 observations")
        if not squares > 0:
            raise ValueError("all observations are equal (sd is 0), so the uncertainty of the "
                             "mean cannot be estimated")
        return {"count": data[0], "mean": data[1], "squares": data[2],
                "df": n - 1, "loc": center, "scale": math.sqrt(squares / (n - 1) / n)}

    # ------------------------------------------------------------- internals

    def _get_posterior(self, name: str):
        self._require(name)
        v = self.variants[name]
        return stats.t(v["df"], loc=v["loc"], scale=v["scale"])

    def _draw(self, name: str, size: int) -> np.ndarray:
        v = self.variants[name]
        return v["loc"] + v["scale"] * self._rng.standard_t(v["df"], size=size)

    # ------------------------------------------------------------- decisions

    def difference(self, variant: str, baseline: str, alpha: float = 0.05) -> Dict[str, object]:
        """Absolute difference ``variant - baseline`` in the unit of the metric.

        Same keys as :meth:`lift`, but defined for every mean, also zero or negative ones.
        """
        sv, sb = self._pair_samples(variant, baseline)
        diff = sv - sb
        lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
        return {
            "mean": float(np.mean(diff)),
            "median": float(np.median(diff)),
            "ci": (float(lo), float(hi)),
            "prob_positive": float(np.mean(diff > 0)),
        }

    def _has_lift(self, baseline: str) -> bool:
        return self._get_posterior(baseline).cdf(0) < 1e-6

    def lift(self, variant: str, baseline: str, alpha: float = 0.05) -> Dict[str, object]:
        """Relative uplift over ``baseline``; see the base class for the returned keys.

        Raises ValueError unless the baseline mean is clearly above zero: a percentage of
        something that may be zero or negative has no meaning. Use :meth:`difference` then.
        """
        self._require(variant, baseline)
        if not self._has_lift(baseline):
            raise ValueError(f"the mean of '{baseline}' is not clearly above zero, so a relative "
                             "lift is not defined; use difference()")
        return super().lift(variant, baseline, alpha)

    def decision(self, threshold: float, min_count: int = 100) -> Dict[str, object]:
        """Stop when the best variant's expected loss is below ``threshold`` and every variant has
        at least ``min_count`` observations.

        ``threshold`` is in the unit of the metric (0.05 = 5 cents per visitor if the metric is
        in euros), so there is no default.
        """
        min_count = _check_count(min_count, "min_count")
        short = [n for n, v in self.variants.items() if v["count"] < min_count]
        return self._decide(threshold, short, f"has fewer than {min_count} observations")

    # ---------------------------------------------------------------- output

    def summary(self) -> str:
        """Print and return a summary; the first variant added is the baseline."""
        probs = self.probability_of_winning()
        losses = self.expected_loss()
        lines = ["=" * 60, "Bayesian Mean Test Summary", "=" * 60, ""]
        baseline = next(iter(self.variants))
        for name, v in self.variants.items():
            ci = self.credible_interval(name)
            sd = math.sqrt(v["squares"] / (v["count"] - 1)) if v["count"] > 1 else 0.0
            lines.append(f"  {name}:")
            lines.append(f"    Mean: {v['mean']:.4f} (sd {sd:.4f}, {v['count']} observations)")
            lines.append(f"    95% Credible Interval: [{ci[0]:.4f}, {ci[1]:.4f}]")
            lines.append(f"    P(best): {probs[name]:.4f}")
            lines.append(f"    Expected loss: {losses[name]:.6f}")
            if name != baseline:
                diff = self.difference(name, baseline)
                lines.append(f"    Difference vs {baseline}: {diff['mean']:+.4f} "
                             f"(95% CI {diff['ci'][0]:+.4f} to {diff['ci'][1]:+.4f})")
                if self._has_lift(baseline):
                    lift = self.lift(name, baseline)
                    lines.append(f"    Lift vs {baseline}: {lift['mean']:+.1%} "
                                 f"(95% CI {lift['ci'][0]:+.1%} to {lift['ci'][1]:+.1%})")
            lines.append("")
        winner = max(probs, key=probs.get)
        lines.append(f"  -> Winner: {winner} (P={probs[winner]:.1%})")
        lines.append("=" * 60)
        text = "\n".join(lines)
        print(text)
        return text
