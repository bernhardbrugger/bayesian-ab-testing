"""Shared machinery of the Bayesian tests: everything that only needs posterior samples.

A concrete test (Beta-Binomial for conversion rates, Gamma-Poisson for event counts) keeps its own
data and tells this class how to draw from the posterior of a variant and what that posterior is.
Variants are kept in insertion order and sampled in that order, so a seeded test gives the same
numbers every run.
"""

from typing import Dict, Optional, Tuple

import numpy as np


def _check_count(value, label: str) -> int:
    if isinstance(value, bool) or not float(value).is_integer() or value < 0:
        raise ValueError(f"{label} must be a non-negative whole number, got {value!r}")
    return int(value)


class _Posteriors:
    """Base class: subclasses provide ``_draw(name, size)`` and ``_get_posterior(name)``."""

    n_samples: int
    variants: Dict[str, Dict[str, float]]

    def _init_common(self, n_samples: int, seed: Optional[int]) -> None:
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        self.n_samples = int(n_samples)
        self.variants = {}
        self._rng = np.random.default_rng(seed)

    def _draw(self, name: str, size: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def _get_posterior(self, name: str):  # pragma: no cover - abstract
        raise NotImplementedError

    def _require(self, *names: str) -> None:
        for name in names:
            if name not in self.variants:
                raise KeyError(f"Variant '{name}' not found.")

    def _sample_posteriors(self) -> Dict[str, np.ndarray]:
        """Draw Monte Carlo samples from all variant posteriors."""
        return {name: self._draw(name, self.n_samples) for name in self.variants}

    def _pair_samples(self, a: str, b: str) -> Tuple[np.ndarray, np.ndarray]:
        self._require(a, b)
        return self._draw(a, self.n_samples), self._draw(b, self.n_samples)

    def probability_of_winning(self) -> Dict[str, float]:
        """Probability that each variant has the highest true rate."""
        if len(self.variants) < 2:
            raise ValueError("Need at least 2 variants")
        samples = self._sample_posteriors()
        names = list(samples.keys())
        stacked = np.column_stack([samples[n] for n in names])
        winners = np.argmax(stacked, axis=1)
        counts = np.bincount(winners, minlength=len(names))
        return {name: float(counts[i] / self.n_samples) for i, name in enumerate(names)}

    def prob_better(self, a: str, b: str) -> float:
        """P(rate of ``a`` > rate of ``b``) for two named variants."""
        sa, sb = self._pair_samples(a, b)
        return float(np.mean(sa > sb))

    def expected_loss(self) -> Dict[str, float]:
        """Expected loss (in the unit of the rate) of choosing each variant.

        The loss of variant V is the average amount by which the best variant beats V
        under the posterior; the variant with the smallest loss is the safest choice.
        """
        samples = self._sample_posteriors()
        names = list(samples.keys())
        stacked = np.column_stack([samples[n] for n in names])
        best = np.max(stacked, axis=1)
        return {name: float(np.mean(best - samples[name])) for name in names}

    def lift(self, variant: str, baseline: str, alpha: float = 0.05) -> Dict[str, object]:
        """Relative uplift of ``variant`` over ``baseline``: (rate_variant - rate_base) / rate_base.

        Returns a dict with the posterior ``mean`` and ``median`` lift, an equal-tailed
        credible interval ``ci`` at level ``1 - alpha`` and ``prob_positive`` (the probability
        that the variant is better). Computed by Monte Carlo from the two posteriors.
        """
        sv, sb = self._pair_samples(variant, baseline)
        rel = (sv - sb) / sb
        lo, hi = np.quantile(rel, [alpha / 2, 1 - alpha / 2])
        return {
            "mean": float(np.mean(rel)),
            "median": float(np.median(rel)),
            "ci": (float(lo), float(hi)),
            "prob_positive": float(np.mean(sv > sb)),
        }

    def credible_interval(self, name: str, alpha: float = 0.05,
                          method: str = "eti") -> Tuple[float, float]:
        """Credible interval of a variant's rate at level ``1 - alpha``.

        method="eti" (default): equal-tailed interval, the quantiles at alpha/2 and 1 - alpha/2.
        method="hdi": highest density interval, the shortest interval holding ``1 - alpha``
        of the posterior mass. Not defined for posteriors that are not single-peaked, where
        it raises ValueError.
        """
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        posterior = self._get_posterior(name)
        if method == "eti":
            lower, upper = posterior.ppf(alpha / 2), posterior.ppf(1 - alpha / 2)
        elif method == "hdi":
            lower, upper = self._hdi(posterior, alpha)
        else:
            raise ValueError("method must be 'eti' or 'hdi'")
        return (round(float(lower), 6), round(float(upper), 6))

    def _hdi(self, dist, alpha: float) -> Tuple[float, float]:
        self._check_hdi(dist)
        from scipy.optimize import minimize_scalar

        def width(p):
            return dist.ppf(p + 1 - alpha) - dist.ppf(p)

        res = minimize_scalar(width, bounds=(0.0, alpha), method="bounded",
                              options={"xatol": 1e-12})
        # the optimum can sit exactly on the boundary (J-shaped posteriors)
        p = min((res.x, 0.0, alpha), key=width)
        return dist.ppf(p), dist.ppf(p + 1 - alpha)

    def _check_hdi(self, dist) -> None:
        """Hook for posteriors that can be U-shaped."""

    def _decide(self, threshold: float, short: list, short_reason: str) -> Dict[str, object]:
        """The expected-loss stopping rule shared by the tests."""
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        if len(self.variants) < 2:
            raise ValueError("Need at least 2 variants")
        losses = self.expected_loss()
        leader = min(losses, key=losses.get)
        loss = losses[leader]
        if short:
            action = "continue"
            reason = f"{', '.join(short)} {short_reason}"
        elif loss < threshold:
            action = "stop"
            reason = f"expected loss of {leader} is {loss:.5f}, below the threshold {threshold:g}"
        else:
            action = "continue"
            reason = f"expected loss of {leader} is {loss:.5f}, not yet below the threshold {threshold:g}"
        return {"action": action, "leader": leader, "expected_loss": loss,
                "threshold": threshold, "reason": reason}
