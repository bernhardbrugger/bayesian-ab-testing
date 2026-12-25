"""How many visitors will a conversion test need? Answered by simulating the stopping rule.

Nothing here needs data: you say what you expect, and the planner runs many invented tests that
look at their numbers at regular intervals and stop by the rule of ``BayesianABTest.decision``.
"""

import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from scipy import special

from ._base import _check_count

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(40)


def _leader_loss(a1, b1, a2, b2):
    """Which of two Beta posteriors leads, and the expected loss of picking it.

    ``loss(1) - loss(2)`` equals ``mean(2) - mean(1)``, so the leader is the one with the higher
    mean. Its loss E[max(trailer - leader, 0)] is the integral of F_leader(x) * (1 - F_trailer(x)),
    which only has weight between the lower tail of the leader and the upper tail of the trailer.
    Works on arrays and has no Monte Carlo error, unlike ``expected_loss()``.
    """
    second = a2 / (a2 + b2) > a1 / (a1 + b1)
    la, lb = np.where(second, a2, a1), np.where(second, b2, b1)
    ta, tb = np.where(second, a1, a2), np.where(second, b1, b2)

    def spread(a, b):
        mean = a / (a + b)
        return mean, np.sqrt(mean * (1 - mean) / (a + b + 1))

    lead_mean, lead_sd = spread(la, lb)
    trail_mean, trail_sd = spread(ta, tb)
    low = np.maximum(0.0, lead_mean - 8 * lead_sd)
    high = np.minimum(1.0, trail_mean + 8 * trail_sd)
    half = (high - low) / 2  # negative without overlap, where the integral is 0 anyway
    x = low[:, None] + half[:, None] * (_NODES + 1)
    inside = (special.betainc(la[:, None], lb[:, None], x)
              * special.betainc(tb[:, None], ta[:, None], 1 - x))
    return second, half * (inside @ _WEIGHTS)


class SampleSizePlan:
    """Result of :func:`plan_sample_size`: ``rows`` (one dict per lift) and ``summary()``."""

    def __init__(self, rows: List[Dict[str, object]], settings: Dict[str, object]):
        self.rows = rows
        self.settings = settings

    def summary(self) -> str:
        """Print the plan as a table and return it as text."""
        s = self.settings
        cap = s["max_trials"]

        def visitors(value):
            return f">{cap:,}" if value is None else f"{value:,}"

        def share(value):
            return "-" if value is None else f"{value:.1%}"

        head = ("true lift", "half stop by", "8 in 10 stop between", "still open", "better picked",
                "avg. cost")
        table = [head]
        for r in self.rows:
            cost = "-" if r["mean_loss"] is None else f"{r['mean_loss']:.5f}"
            table.append((f"{r['lift']:+.1%}", visitors(r["median"]),
                          f"{visitors(r['p10'])} - {visitors(r['p90'])}",
                          share(r["unfinished"]), share(r["picked_better"]), cost))
        widths = [max(len(row[i]) for row in table) for i in range(len(head))]
        lines = [
            f"Visitors per variant until the test stops (baseline {s['baseline']:.2%}, "
            f"threshold {s['threshold']:g})",
            f"{s['simulations']:,} simulated tests per line, a look every {s['check_every']:,} "
            f"visitors per variant, given up at {cap:,}",
            "",
        ]
        lines += ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in table]
        lines += [
            "",
            "better picked: share of the stopped tests that chose the truly better variant.",
            "avg. cost: conversion rate given up by the pick, averaged over the stopped tests.",
        ]
        text = "\n".join(lines)
        print(text)
        return text


def _simulate(rng, rates, threshold, check_every, looks, min_trials, simulations, prior):
    """Run the tests of one line; returns visitors at the stop (0 = never) and the pick."""
    stopped_at = np.zeros(simulations, dtype=np.int64)
    picked_second = np.zeros(simulations, dtype=bool)
    running = np.arange(simulations)
    wins = np.zeros((2, simulations), dtype=np.int64)
    for look in range(1, looks + 1):
        n = look * check_every
        wins += rng.binomial(check_every, np.array(rates)[:, None], size=(2, running.size))
        if n < min_trials:
            continue
        alpha, beta = prior[0] + wins, prior[1] + n - wins
        second, loss = _leader_loss(alpha[0], beta[0], alpha[1], beta[1])
        stop = loss < threshold
        stopped_at[running[stop]] = n
        picked_second[running[stop]] = second[stop]
        running, wins = running[~stop], wins[:, ~stop]
        if not running.size:
            break
    return stopped_at, picked_second


def plan_sample_size(baseline: float, lift: Union[float, Sequence[float]], threshold: float = 0.001,
                     check_every: int = 500, min_trials: int = 100, max_trials: int = 100_000,
                     simulations: int = 1_000, prior_alpha: float = 1.0, prior_beta: float = 1.0,
                     seed: Optional[int] = None) -> SampleSizePlan:
    """Simulate how many visitors a two-variant conversion test needs until it stops.

    Every simulated test adds ``check_every`` visitors to each variant, looks, and stops as
    ``BayesianABTest.decision(threshold, min_trials)`` would.

    Parameters
    ----------
    baseline : float
        Conversion rate of the current version, e.g. 0.10.
    lift : float or list of floats
        True relative uplift of the new version, e.g. 0.05 for 10 % -> 10.5 %. Give several to see
        what happens when you are wrong about it; 0 means the change does nothing.
    threshold : float
        Threshold of caring in absolute conversion rate, as in ``decision()``.
    check_every : int
        Visitors per variant between two looks, for example the visitors of one day.
    min_trials, prior_alpha, prior_beta
        As in ``BayesianABTest``; use the values you will use in the real test.
    max_trials : int
        Visitors per variant after which a simulated test is given up.
    simulations : int
        Simulated tests per lift.
    seed : int, optional
        Same seed, same plan. The numbers of one lift do not depend on the other lifts.

    Returns
    -------
    SampleSizePlan
        ``rows`` holds per lift: ``lift``, ``median``, ``p10`` and ``p90`` (visitors per variant;
        None when that share of the tests had not stopped by ``max_trials``), ``unfinished``
        (share given up), ``picked_better`` (None for a lift of 0) and ``mean_loss``. The last
        two only cover tests that stopped, and are None if none did.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    lifts = [float(x) for x in np.atleast_1d(lift)]
    if not lifts:
        raise ValueError("lift must hold at least one value")
    for x in lifts:
        if not 0 < baseline * (1 + x) < 1:
            raise ValueError(f"a lift of {x:g} turns the baseline {baseline:g} into a rate "
                             "outside 0 to 1")
    if not threshold > 0:
        raise ValueError("threshold must be > 0")
    if not (prior_alpha > 0 and prior_beta > 0):
        raise ValueError("prior_alpha and prior_beta must be > 0")
    check_every = _check_count(check_every, "check_every")
    min_trials = _check_count(min_trials, "min_trials")
    max_trials = _check_count(max_trials, "max_trials")
    simulations = _check_count(simulations, "simulations")
    if check_every < 1 or simulations < 1:
        raise ValueError("check_every and simulations must be >= 1")
    looks = max_trials // check_every
    max_trials = looks * check_every  # the last look that really happens
    if max_trials < max(min_trials, 1):
        raise ValueError("max_trials leaves no look: it must reach check_every and min_trials")

    entropy = np.random.SeedSequence(seed)
    rows = []
    for x in lifts:
        rates = (baseline, baseline * (1 + x))
        stopped_at, second = _simulate(np.random.default_rng(entropy), rates, threshold,
                                       check_every, looks, min_trials, simulations,
                                       (prior_alpha, prior_beta))
        done = stopped_at > 0
        ordered = np.sort(np.where(done, stopped_at, max_trials + 1))

        def reached(q):
            value = int(ordered[math.ceil(q * simulations) - 1])
            return None if value > max_trials else value

        row = {"lift": x, "median": reached(0.5), "p10": reached(0.1), "p90": reached(0.9),
               "unfinished": float(np.mean(~done)), "picked_better": None, "mean_loss": None}
        if done.any():
            better = second[done] == (rates[1] > rates[0])
            row["mean_loss"] = float(np.mean(~better) * abs(rates[1] - rates[0]))
            if rates[0] != rates[1]:
                row["picked_better"] = float(np.mean(better))
        rows.append(row)
    return SampleSizePlan(rows, {
        "baseline": baseline, "threshold": threshold, "check_every": check_every,
        "min_trials": min_trials, "max_trials": max_trials, "simulations": simulations,
        "prior_alpha": prior_alpha, "prior_beta": prior_beta, "seed": seed,
    })
