"""Core Bayesian A/B testing implementation (Beta-Binomial model)."""

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

from ._base import _check_count, _Posteriors


class BayesianABTest(_Posteriors):
    """Bayesian A/B test using a Beta-Binomial conjugate model.

    Parameters
    ----------
    prior_alpha : float
        Alpha parameter of the Beta prior (default: 1 = uniform).
    prior_beta : float
        Beta parameter of the Beta prior (default: 1 = uniform).
    n_samples : int
        Number of Monte Carlo samples for probability estimation.
    seed : int, optional
        Seed for the random number generator. With a seed, repeated runs of the same
        script give identical results.
    """

    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0,
                 n_samples: int = 100_000, seed: Optional[int] = None):
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError("prior_alpha and prior_beta must be > 0")
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self._init_common(n_samples, seed)

    # ------------------------------------------------------------------ data

    def add_variant(self, name: str, successes: int, trials: int) -> None:
        """Add a variant with observed data.

        Raises ValueError for negative or non-integer counts, ``trials < successes`` and
        for a name that already exists (use :meth:`add_observations` to add more data).
        """
        successes = _check_count(successes, "successes")
        trials = _check_count(trials, "trials")
        if trials < successes:
            raise ValueError("Trials must be >= successes")
        if name in self.variants:
            raise ValueError(f"Variant '{name}' already exists. Use add_observations to add data.")
        self.variants[name] = {
            "alpha": self.prior_alpha + successes,
            "beta": self.prior_beta + trials - successes,
            "successes": successes,
            "trials": trials,
        }

    def add_observations(self, name: str, successes: int, trials: int) -> None:
        """Add more observations (``successes`` out of ``trials``) to an existing variant."""
        if name not in self.variants:
            raise KeyError(f"Variant '{name}' not found. Use add_variant first.")
        successes = _check_count(successes, "successes")
        trials = _check_count(trials, "trials")
        if trials < successes:
            raise ValueError("Trials must be >= successes")
        v = self.variants[name]
        v["alpha"] += successes
        v["beta"] += trials - successes
        v["successes"] += successes
        v["trials"] += trials

    # ------------------------------------------------------------- internals

    def _get_posterior(self, name: str):
        """The Beta posterior distribution of a variant."""
        if name not in self.variants:
            raise KeyError(f"Variant '{name}' not found.")
        v = self.variants[name]
        return stats.beta(v["alpha"], v["beta"])

    def _draw(self, name: str, size: int) -> np.ndarray:
        v = self.variants[name]
        return self._rng.beta(v["alpha"], v["beta"], size=size)

    def _check_hdi(self, dist) -> None:
        a, b = dist.args
        if a <= 1 and b <= 1:
            raise ValueError("The posterior is U-shaped; a highest density interval is not "
                             "a single interval. Use method='eti'.")

    # ------------------------------------------------------------- decisions

    def decision(self, threshold: float = 0.001, min_trials: int = 100) -> Dict[str, object]:
        """A stopping rule based on expected loss ("threshold of caring").

        Stop when the best variant's expected loss falls below ``threshold`` (in absolute
        conversion rate, e.g. 0.001 = 0.1 percentage points) and every variant has at least
        ``min_trials`` observations; otherwise keep collecting data. Choose ``threshold`` from
        what a wrong pick would cost you, not from the data.

        Because the rule bounds the loss you accept, it stays meaningful when you check the
        test every day, unlike a p-value. It does not make a tiny sample trustworthy: keep
        ``min_trials`` high enough that the Beta-Binomial model and your prior make sense.

        Returns ``{"action": "stop" | "continue", "leader", "expected_loss", "threshold",
        "reason"}``; the leader is the variant with the smallest expected loss.
        """
        min_trials = _check_count(min_trials, "min_trials")
        short = [n for n, v in self.variants.items() if v["trials"] < min_trials]
        return self._decide(threshold, short, f"has fewer than {min_trials} trials")

    # ---------------------------------------------------------------- output

    def posterior_plot(self, figsize: Tuple[int, int] = (10, 6),
                       credible_level: float = 0.95, ax=None, show: bool = True):
        """Plot the posterior distributions of all variants and return the matplotlib Axes.

        Parameters
        ----------
        figsize : tuple
            Figure size (ignored when ``ax`` is given).
        credible_level : float
            Credible interval level to shade.
        ax : matplotlib Axes, optional
            Draw into an existing Axes.
        show : bool
            Call ``plt.show()`` (default). Pass False to save or embed the figure yourself.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            # Not "pip install bayesian-ab-testing[plot]": that name on PyPI is a different
            # project, so the hint would install someone else's package.
            raise ImportError("posterior_plot needs matplotlib: pip install matplotlib") from e

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        alpha = 1 - credible_level

        for name, v in self.variants.items():
            dist = stats.beta(v["alpha"], v["beta"])
            x = np.linspace(dist.ppf(0.001), dist.ppf(0.999), 1000)
            y = dist.pdf(x)
            line, = ax.plot(x, y, label=name, linewidth=2)

            # Shade credible interval
            ci_low, ci_high = dist.ppf(alpha / 2), dist.ppf(1 - alpha / 2)
            mask = (x >= ci_low) & (x <= ci_high)
            ax.fill_between(x[mask], y[mask], alpha=0.2, color=line.get_color())

        ax.set_xlabel("Conversion Rate", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Posterior Distributions", fontsize=14)
        ax.legend(fontsize=11)
        ax.figure.tight_layout()
        if show:
            plt.show()
        return ax

    def summary(self) -> str:
        """Print a human-readable summary of the test and return it as text.

        The first variant added is treated as the baseline for the lift lines.
        """
        probs = self.probability_of_winning()
        losses = self.expected_loss()
        lines = ["=" * 60, "Bayesian A/B Test Summary", "=" * 60, ""]
        baseline = next(iter(self.variants))

        for name, v in self.variants.items():
            ci = self.credible_interval(name)
            rate = f"{v['successes'] / v['trials']:.4f}" if v["trials"] else "n/a"
            lines.append(f"  {name}:")
            lines.append(f"    Conversion rate: {rate} ({v['successes']}/{v['trials']})")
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
