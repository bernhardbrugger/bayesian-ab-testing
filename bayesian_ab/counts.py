"""Bayesian comparison of count metrics (Gamma-Poisson model).

For things that happen any number of times per unit of exposure: purchases per visitor, messages per
user, errors per thousand requests. Each variant has a count of events and an exposure (visitors,
users, hours, requests); the rate is events per unit of exposure.
"""

from typing import Dict, Optional, Tuple

from scipy import stats

from ._base import _check_count, _Posteriors


def _check_exposure(value) -> float:
    if isinstance(value, bool):
        raise ValueError(f"exposure must be a positive number, got {value!r}")
    number = float(value)
    if not number > 0 or number == float("inf"):
        raise ValueError(f"exposure must be a positive number, got {value!r}")
    return number


class BayesianCountTest(_Posteriors):
    """Bayesian test for event rates using a Gamma-Poisson conjugate model.

    Parameters
    ----------
    prior_shape, prior_rate : float
        Gamma prior on the rate (defaults 1 and 1: the prior carries the weight of one unit of
        exposure with one event, so it hardly matters once there is real data).
    n_samples : int
        Number of Monte Carlo samples.
    seed : int, optional
        Seed for reproducible results.

    Notes
    -----
    The model assumes events arrive independently at a constant rate within a variant (Poisson).
    If a few users produce most of the events, the real uncertainty is larger than reported; check
    the variance of events per user against their mean before trusting a narrow interval.
    """

    def __init__(self, prior_shape: float = 1.0, prior_rate: float = 1.0,
                 n_samples: int = 100_000, seed: Optional[int] = None):
        if prior_shape <= 0 or prior_rate <= 0:
            raise ValueError("prior_shape and prior_rate must be > 0")
        self.prior_shape = prior_shape
        self.prior_rate = prior_rate
        self._init_common(n_samples, seed)

    def add_variant(self, name: str, events: int, exposure: float) -> None:
        """Add a variant with observed data: ``events`` happened over ``exposure`` units."""
        events = _check_count(events, "events")
        exposure = _check_exposure(exposure)
        if name in self.variants:
            raise ValueError(f"Variant '{name}' already exists. Use add_observations to add data.")
        self.variants[name] = {
            "shape": self.prior_shape + events,
            "rate": self.prior_rate + exposure,
            "events": events,
            "exposure": exposure,
        }

    def add_observations(self, name: str, events: int, exposure: float) -> None:
        """Add more events and exposure to an existing variant."""
        if name not in self.variants:
            raise KeyError(f"Variant '{name}' not found. Use add_variant first.")
        events = _check_count(events, "events")
        exposure = _check_exposure(exposure)
        v = self.variants[name]
        v["shape"] += events
        v["rate"] += exposure
        v["events"] += events
        v["exposure"] += exposure

    def _get_posterior(self, name: str):
        self._require(name)
        v = self.variants[name]
        return stats.gamma(v["shape"], scale=1.0 / v["rate"])

    def _draw(self, name: str, size: int):
        v = self.variants[name]
        return self._rng.gamma(v["shape"], 1.0 / v["rate"], size=size)

    def decision(self, threshold: float = 0.001, min_exposure: float = 100) -> Dict[str, object]:
        """Stop when the best variant's expected loss (events per unit of exposure) is below
        ``threshold`` and every variant has at least ``min_exposure`` exposure."""
        min_exposure = _check_exposure(min_exposure)
        short = [n for n, v in self.variants.items() if v["exposure"] < min_exposure]
        return self._decide(threshold, short, f"has less than {min_exposure:g} exposure")

    def summary(self) -> str:
        """Print and return a summary; the first variant added is the baseline for the lift."""
        probs = self.probability_of_winning()
        losses = self.expected_loss()
        lines = ["=" * 60, "Bayesian Count Test Summary", "=" * 60, ""]
        baseline = next(iter(self.variants))
        for name, v in self.variants.items():
            ci: Tuple[float, float] = self.credible_interval(name)
            lines.append(f"  {name}:")
            lines.append(f"    Rate: {v['events'] / v['exposure']:.4f} "
                         f"({v['events']} events / {v['exposure']:g} exposure)")
            lines.append(f"    95% Credible Interval: [{ci[0]:.4f}, {ci[1]:.4f}]")
            lines.append(f"    P(best): {probs[name]:.4f}")
            lines.append(f"    Expected loss: {losses[name]:.6f}")
            if name != baseline:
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
