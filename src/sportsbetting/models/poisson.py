"""Dixon-Coles goal model for international football.

Each team has an **attack** and **defence** strength; a global **home advantage** applies
only at non-neutral venues (important for World Cups, which are mostly neutral). Expected
goals for home team *i* vs away team *j*:

    log E[home goals] = attack_i - defence_j + gamma * home_field
    log E[away goals] = attack_j - defence_i

Goals are Poisson, with the **Dixon-Coles low-score correction** (`tau`, parameter `rho`)
that fixes the well-known under-counting of 0-0/1-0/0-1/1-1 by the independent Poisson, and
**exponential time-decay weighting** (half-life in days) so recent form counts more.

Fitting is the classic two-step (fast + robust): (1) weighted Poisson regression for
attack/defence/gamma via L-BFGS with an analytic gradient and a small ridge penalty (which
also resolves the attack/defence location indeterminacy); (2) a cheap 1-D optimisation of
`rho` on the full Dixon-Coles likelihood holding the rest fixed.

From the fitted rates we build the full scoreline matrix, which yields 1X2 probabilities
(and any goals-based market) and feeds the Monte-Carlo tournament simulator.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from .. import config as _cfg

logger = logging.getLogger(__name__)


def _decay_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_days: float) -> np.ndarray:
    age_days = (ref_date - dates).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, 0.0, None)
    return 0.5 ** (age_days / half_life_days)


def _tau(home_goals, away_goals, lam, mu, rho):
    """Dixon-Coles low-score dependence factor (elementwise)."""
    t = np.ones_like(lam, dtype=float)
    m00 = (home_goals == 0) & (away_goals == 0)
    m01 = (home_goals == 0) & (away_goals == 1)
    m10 = (home_goals == 1) & (away_goals == 0)
    m11 = (home_goals == 1) & (away_goals == 1)
    t[m00] = 1.0 - lam[m00] * mu[m00] * rho
    t[m01] = 1.0 + lam[m01] * rho
    t[m10] = 1.0 + mu[m10] * rho
    t[m11] = 1.0 - rho
    return t


class DixonColesModel:
    def __init__(self, half_life_days: float = 730.0, max_goals: int = 10, reg: float = 0.01):
        self.half_life_days = half_life_days
        self.max_goals = max_goals
        self.reg = reg
        self.teams_: list[str] = []
        self.index_: dict[str, int] = {}
        self.attack_: np.ndarray | None = None
        self.defence_: np.ndarray | None = None
        self.home_adv_: float = 0.0
        self.rho_: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "DixonColesModel":
        cfg = cfg or _cfg.load_config()
        g = cfg.get("goal_model", {})
        return cls(
            half_life_days=g.get("time_decay_half_life_days", 730.0),
            max_goals=g.get("max_goals", 10),
        )

    # --- fitting -----------------------------------------------------------
    def fit(self, matches: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> "DixonColesModel":
        df = matches.dropna(subset=["home_score", "away_score"]).copy()
        if ref_date is None:
            ref_date = df["date"].max() + pd.Timedelta(days=1)

        self.teams_ = sorted(set(df["home_team"]) | set(df["away_team"]))
        self.index_ = {t: i for i, t in enumerate(self.teams_)}
        n = len(self.teams_)

        hi = df["home_team"].map(self.index_).to_numpy()
        ai = df["away_team"].map(self.index_).to_numpy()
        hg = df["home_score"].to_numpy(dtype=float)
        ag = df["away_score"].to_numpy(dtype=float)
        home_field = (~df["neutral"].astype(bool)).to_numpy(dtype=float)
        w = _decay_weights(df["date"], ref_date, self.half_life_days)

        # Step 1: weighted independent-Poisson fit (attack, defence, gamma).
        def neg_loglik_grad(params):
            att = params[:n]
            dfc = params[n:2 * n]
            gamma = params[2 * n]
            log_lam = att[hi] - dfc[ai] + gamma * home_field
            log_mu = att[ai] - dfc[hi]
            lam = np.exp(log_lam)
            mu = np.exp(log_mu)
            ll = w * (hg * log_lam - lam + ag * log_mu - mu)
            nll = -ll.sum() + self.reg * (att @ att + dfc @ dfc)

            # residuals
            rh = w * (hg - lam)   # d ll / d log_lam
            rm = w * (ag - mu)    # d ll / d log_mu
            g_att = np.zeros(n)
            g_def = np.zeros(n)
            np.add.at(g_att, hi, rh)   # home attacking
            np.add.at(g_att, ai, rm)   # away attacking
            np.add.at(g_def, ai, -rh)  # away defending vs home goals
            np.add.at(g_def, hi, -rm)  # home defending vs away goals
            g_gamma = (rh * home_field).sum()
            grad = np.empty(2 * n + 1)
            grad[:n] = -g_att + 2 * self.reg * att
            grad[n:2 * n] = -g_def + 2 * self.reg * dfc
            grad[2 * n] = -g_gamma
            return nll, grad

        x0 = np.zeros(2 * n + 1)
        x0[2 * n] = 0.25  # home advantage prior
        res = minimize(neg_loglik_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 500})
        self.attack_ = res.x[:n]
        self.defence_ = res.x[n:2 * n]
        self.home_adv_ = float(res.x[2 * n])

        # Step 2: fit rho on the full Dixon-Coles likelihood, others fixed.
        log_lam = self.attack_[hi] - self.defence_[ai] + self.home_adv_ * home_field
        log_mu = self.attack_[ai] - self.defence_[hi]
        lam = np.exp(log_lam)
        mu = np.exp(log_mu)

        def neg_ll_rho(rho):
            t = _tau(hg, ag, lam, mu, rho)
            return -(w * np.log(np.maximum(t, 1e-10))).sum()

        r = minimize_scalar(neg_ll_rho, bounds=(-0.2, 0.2), method="bounded")
        self.rho_ = float(r.x)
        logger.info("Dixon-Coles fit: %d teams, home_adv=%.3f, rho=%.3f",
                    n, self.home_adv_, self.rho_)
        return self

    # --- prediction --------------------------------------------------------
    def _rates(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        a = self.attack_
        d = self.defence_
        ih = self.index_.get(home)
        ia = self.index_.get(away)
        att_h = a[ih] if ih is not None else 0.0
        def_h = d[ih] if ih is not None else 0.0
        att_a = a[ia] if ia is not None else 0.0
        def_a = d[ia] if ia is not None else 0.0
        gamma = 0.0 if neutral else self.home_adv_
        lam = np.exp(att_h - def_a + gamma)
        mu = np.exp(att_a - def_h)
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str, neutral: bool) -> np.ndarray:
        """Joint probability matrix P[x, y] of home x goals, away y goals."""
        lam, mu = self._rates(home, away, neutral)
        k = np.arange(self.max_goals + 1)
        ph = poisson.pmf(k, lam)
        pa = poisson.pmf(k, mu)
        mat = np.outer(ph, pa)
        # Apply the Dixon-Coles correction to the four low-score cells.
        mat[0, 0] *= 1.0 - lam * mu * self.rho_
        mat[0, 1] *= 1.0 + lam * self.rho_
        mat[1, 0] *= 1.0 + mu * self.rho_
        mat[1, 1] *= 1.0 - self.rho_
        mat = np.clip(mat, 0.0, None)
        return mat / mat.sum()

    def predict_one(self, home: str, away: str, neutral: bool) -> np.ndarray:
        """Return [P(home win), P(draw), P(away win)] for a single match."""
        mat = self.score_matrix(home, away, neutral)
        p_home = np.tril(mat, -1).sum()   # x > y
        p_draw = np.trace(mat)            # x == y
        p_away = np.triu(mat, 1).sum()    # x < y
        return np.array([p_home, p_draw, p_away])

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        rows = [
            self.predict_one(r.home_team, r.away_team, bool(r.neutral))
            for r in matches.itertuples(index=False)
        ]
        return np.vstack(rows)
