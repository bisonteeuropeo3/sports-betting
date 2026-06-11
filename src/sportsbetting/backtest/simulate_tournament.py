"""Monte-Carlo simulation of the 2022 World Cup bracket.

Given a fitted goal model (Dixon-Coles), we replay the entire tournament thousands of
times: simulate every group match by sampling a scoreline from the model, rank the groups
with the real tiebreakers (points -> goal difference -> goals for), then play out the fixed
knockout bracket (drawn knockouts resolved by a strength-weighted "penalty shootout").
Aggregating across simulations gives each team's probability of escaping the group,
reaching the final, and lifting the trophy — the "who wins the cup" view.

All World Cup matches are treated as neutral-venue (the host advantage for Qatar is
negligible and Qatar exited in the group stage anyway).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..models.poisson import DixonColesModel

logger = logging.getLogger(__name__)

# Actual 2022 group composition (names match the martj42 dataset).
GROUPS_2022: dict[str, list[str]] = {
    "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
    "B": ["England", "Iran", "United States", "Wales"],
    "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "Costa Rica", "Germany", "Japan"],
    "F": ["Belgium", "Canada", "Morocco", "Croatia"],
    "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
    "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
}

# Round-of-16 leaf order (group winner "X1" / runner-up "X2"). Standard single-elimination
# folding of this list reproduces the real QF/SF/Final tree.
R16_SLOTS: list[tuple[str, str]] = [
    ("A1", "B2"), ("C1", "D2"), ("E1", "F2"), ("G1", "H2"),
    ("B1", "A2"), ("D1", "C2"), ("F1", "E2"), ("H1", "G2"),
]


class _MatchSampler:
    """Cached scoreline sampler + shootout odds for one ordered matchup."""

    __slots__ = ("cdf", "max_goals", "p_home", "p_away")

    def __init__(self, model: DixonColesModel, home: str, away: str):
        mat = model.score_matrix(home, away, neutral=True)
        self.max_goals = model.max_goals
        self.cdf = mat.ravel().cumsum()
        self.p_home = float(np.tril(mat, -1).sum())
        self.p_away = float(np.triu(mat, 1).sum())

    def sample(self, rng: np.random.Generator) -> tuple[int, int]:
        idx = int(np.searchsorted(self.cdf, rng.random()))
        return divmod(idx, self.max_goals + 1)

    def knockout_winner(self, rng: np.random.Generator, home: str, away: str) -> str:
        x, y = self.sample(rng)
        if x > y:
            return home
        if y > x:
            return away
        # Draw -> penalty shootout, slight edge to the stronger side.
        p = self.p_home / (self.p_home + self.p_away) if (self.p_home + self.p_away) > 0 else 0.5
        return home if rng.random() < p else away


@dataclass
class SimulationResult:
    n_sims: int
    table: pd.DataFrame  # per-team probabilities, sorted by champion prob


def _simulate_group(teams, samplers, rng) -> list[str]:
    """Return the group's teams ordered by final standing (winner first)."""
    pts = dict.fromkeys(teams, 0)
    gf = dict.fromkeys(teams, 0)
    ga = dict.fromkeys(teams, 0)
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            h, a = teams[i], teams[j]
            xh, xa = samplers[(h, a)].sample(rng)
            gf[h] += xh; ga[h] += xa; gf[a] += xa; ga[a] += xh
            if xh > xa:
                pts[h] += 3
            elif xa > xh:
                pts[a] += 3
            else:
                pts[h] += 1; pts[a] += 1
    # Rank: points, then goal difference, then goals for, then random jitter.
    return sorted(teams, key=lambda t: (pts[t], gf[t] - ga[t], gf[t], rng.random()), reverse=True)


def simulate(model: DixonColesModel, n_sims: int = 20000, seed: int = 42) -> SimulationResult:
    rng = np.random.default_rng(seed)
    teams_all = [t for g in GROUPS_2022.values() for t in g]

    # Pre-build samplers for both orientations of every group fixture (fixed each sim).
    samplers: dict[tuple[str, str], _MatchSampler] = {}
    for teams in GROUPS_2022.values():
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                h, a = teams[i], teams[j]
                samplers[(h, a)] = _MatchSampler(model, h, a)

    ko_cache: dict[tuple[str, str], _MatchSampler] = {}

    def ko_sampler(h: str, a: str) -> _MatchSampler:
        key = (h, a)
        s = ko_cache.get(key)
        if s is None:
            s = ko_cache[key] = _MatchSampler(model, h, a)
        return s

    counts = {t: {"r16": 0, "qf": 0, "sf": 0, "final": 0, "champion": 0} for t in teams_all}
    group_winner = dict.fromkeys(teams_all, 0)

    for _ in range(n_sims):
        standings: dict[str, list[str]] = {}
        for g, teams in GROUPS_2022.items():
            standings[g] = _simulate_group(teams, samplers, rng)
            group_winner[standings[g][0]] += 1

        def slot(code: str) -> str:
            return standings[code[0]][int(code[1]) - 1]

        # Round of 16 leaves in bracket order.
        bracket = [(slot(s1), slot(s2)) for s1, s2 in R16_SLOTS]
        for h, a in bracket:
            counts[h]["r16"] += 1; counts[a]["r16"] += 1

        # Fold the single-elimination tree: R16 -> QF -> SF -> Final.
        round_names = ["qf", "sf", "final"]
        winners = [ko_sampler(h, a).knockout_winner(rng, h, a) for h, a in bracket]
        for rname in round_names:
            for w in winners:
                counts[w][rname] += 1
            winners = [
                ko_sampler(winners[k], winners[k + 1]).knockout_winner(rng, winners[k], winners[k + 1])
                for k in range(0, len(winners), 2)
            ]
        counts[winners[0]]["champion"] += 1

    rows = []
    for t in teams_all:
        c = counts[t]
        rows.append({
            "team": t,
            "P(win group)": group_winner[t] / n_sims,
            "P(reach R16)": c["r16"] / n_sims,
            "P(reach QF)": c["qf"] / n_sims,
            "P(reach SF)": c["sf"] / n_sims,
            "P(reach final)": c["final"] / n_sims,
            "P(champion)": c["champion"] / n_sims,
        })
    table = pd.DataFrame(rows).sort_values("P(champion)", ascending=False).reset_index(drop=True)
    return SimulationResult(n_sims=n_sims, table=table)


def verify_team_names(model: DixonColesModel) -> list[str]:
    """Return any group-stage team names the model has never seen (would use avg rates)."""
    return [t for g in GROUPS_2022.values() for t in g if t not in model.index_]
