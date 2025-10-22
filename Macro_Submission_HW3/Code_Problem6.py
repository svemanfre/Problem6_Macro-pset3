#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# === Cass–Koopmans: Problem 6 outputs ===
# - Baseline params: beta=0.95, delta=0.02, alpha=0.33, A=1, gamma=2
# - k0 = k_ss / 10
# - Transition via shooting/bisection to hit k_T ≈ k_ss
# - Arrow–Debreu prices: q_{t0}^t = beta^(t-t0) * u'(c_t)/u'(c_{t0})
# - n-year zero-coupon yield: y_n(t0) = -(1/n) log q_{t0}^{t0+n}
# - Saves figures and CSVs to your Desktop

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------
# Model
# ------------------------------

@dataclass
class PlanningProblem:
    gamma: float = 2.0   # CRRA
    beta: float = 0.95
    delta: float = 0.02
    alpha: float = 0.33
    A: float = 1.0

    # Utility (CRRA; log if gamma==1)
    def u(self, c):
        g = self.gamma
        return np.log(c) if g == 1.0 else c**(1.0-g)/(1.0-g)
    def u_prime(self, c):
        g = self.gamma
        return 1.0/c if g == 1.0 else c**(-g)
    def u_prime_inv(self, x):
        g = self.gamma
        return 1.0/x if g == 1.0 else x**(-1.0/g)

    # Technology
    def f(self, k):
        return self.A * k**self.alpha
    def f_prime(self, k):
        return self.alpha * self.A * k**(self.alpha - 1.0)
    def f_prime_inv(self, x):
        # inverse of f'(k) = alpha*A*k^(alpha-1)
        return (x/(self.A*self.alpha))**(1.0/(self.alpha - 1.0))

def steady_state(pp: PlanningProblem):
    """ Steady state solves beta * [ f'(k_ss) + 1 - delta ] = 1 """
    rho = 1.0/pp.beta - 1.0
    k_ss = pp.f_prime_inv(rho + pp.delta)
    c_ss = pp.f(k_ss) - pp.delta * k_ss
    return k_ss, c_ss

def next_step(pp: PlanningProblem, k, c):
    """
    State transition + Euler:
      k_{t+1} = f(k_t) + (1-delta)k_t - c_t
      u'(c_t) = beta * u'(c_{t+1}) * (f'(k_{t+1}) + 1 - delta)
               => c_{t+1} = u'_inv( u'(c_t) / [beta*(f'(k_{t+1})+1-delta)] )
    """
    k_next = pp.f(k) + (1.0 - pp.delta)*k - c
    if k_next <= 0.0:
        return None, None
    x = pp.u_prime(c) / (pp.beta * (pp.f_prime(k_next) + (1.0 - pp.delta)))
    if x <= 0.0:
        return None, None
    c_next = pp.u_prime_inv(x)
    if c_next <= 0.0:
        return None, None
    return k_next, c_next

def shooting_path(pp: PlanningProblem, k0, c0, T):
    """
    Simulate T steps (0..T) with initial (k0, c0).
    Returns c_path, k_path (both length T+1) or None if infeasible.
    """
    # feasibility at t=0
    if c0 <= 0.0 or c0 >= pp.f(k0):  # cannot consume more than output
        return None

    c = np.empty(T+1)
    k = np.empty(T+1)
    c[0], k[0] = c0, k0

    for t in range(T):
        k_next, c_next = next_step(pp, k[t], c[t])
        if (k_next is None) or (c_next is None):
            return None
        k[t+1], c[t+1] = k_next, c_next

    return c, k

def bisection_on_c0(pp: PlanningProblem, k0, T, k_target, tol=1e-7, max_iter=200):
    """
    Choose c0 in [low, high] so that k_T ≈ k_target.
    Returns (c_path, k_path).
    """
    low = 1e-12
    high = pp.f(k0) - 1e-12
    best = None

    for _ in range(max_iter):
        c0 = 0.5*(low + high)
        out = shooting_path(pp, k0, c0, T)
        if out is None:      # infeasible path -> lower c0
            high = c0
            continue
        c_path, k_path = out
        best = (c_path, k_path)
        err = k_path[-1] - k_target
        if abs(err) < tol:
            return c_path, k_path
        if err > 0:
            # too much capital left -> consume more -> raise c0
            low = c0
        else:
            high = c0

    # return last feasible if not converged
    return best

# Pricing kernel and yields
def q_generic(pp: PlanningProblem, t0, c_path):
    """
    Arrow–Debreu prices normalized at t0:
      q_{t0}^t = beta^(t-t0) * u'(c_t)/u'(c_{t0}), t=t0..T
    Returns array of length T+1-t0 with q[0]=1.
    """
    T = len(c_path) - 1
    out = np.zeros(T+1 - t0)
    out[0] = 1.0
    up0 = pp.u_prime(c_path[t0])
    for t in range(t0+1, T+1):
        out[t - t0] = (pp.beta ** (t - t0)) * pp.u_prime(c_path[t]) / up0
    return out

def yields_from_q(q):
    """
    n-period zero-coupon yield y_n = -(1/n) log q_n, for n=1..len(q)-1.
    """
    n = np.arange(1, len(q))
    return -np.log(q[1:]) / n

def yield_series_r1_r10(pp: PlanningProblem, c_path):
    """ Build time series of 1y and 10y yields along the transition. """
    T = len(c_path) - 1
    r1 = np.full(T+1, np.nan)
    r10 = np.full(T+1, np.nan)
    for t0 in range(T+1):
        q = q_generic(pp, t0, c_path)
        y = yields_from_q(q)
        if len(y) >= 1:
            r1[t0] = y[0]
        if len(y) >= 10:
            r10[t0] = y[9]
    return r1, r10

# ------------------------------
# Main: compute + save outputs
# ------------------------------
if __name__ == "__main__":
    # Save location
    DESKTOP = Path.home() / "Desktop"

    # Baseline params and steady state
    pp = PlanningProblem(gamma=2.0, beta=0.95, delta=0.02, alpha=0.33, A=1.0)
    k_ss, c_ss = steady_state(pp)
    r_star = 1.0/pp.beta - 1.0  # steady-state real rate

    # Horizon and initial capital
    T = 200
    k0 = k_ss / 10.0

    # Transition path (shoot so that k_T ≈ k_ss)
    c_path, k_path = bisection_on_c0(pp, k0, T, k_ss)
    if (c_path is None) or (k_path is None):
        raise RuntimeError("Bisection did not find a feasible path.")

    # Yields: baseline gamma=2
    r1, r10 = yield_series_r1_r10(pp, c_path)

    # ---- Figure 1: Baseline yields (1y and 10y) ----
    fig1, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(r1, label="1-year yield")
    ax[0].axhline(r_star, ls="--", lw=1, color="k", label="steady state")
    ax[0].set_ylabel("r1")
    ax[0].legend()

    ax[1].plot(r10, label="10-year yield")
    ax[1].axhline(r_star, ls="--", lw=1, color="k", label="steady state")
    ax[1].set_xlabel("t0")
    ax[1].set_ylabel("r10")
    ax[1].legend()

    fig1.suptitle("Problem 6: Baseline yields (gamma=2)")
    fig1.tight_layout()
    fig1.savefig(DESKTOP / "ck_baseline_yields_gamma2.png", dpi=200)

    # ---- Figure 2 and 3: Comparative statics in gamma ----
    gammas = [1.1, 2.0, 4.0, 6.0, 8.0]
    r1_dict, r10_dict = {}, {}

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    for g in gammas:
        pp_g = PlanningProblem(gamma=g, beta=pp.beta, delta=pp.delta, alpha=pp.alpha, A=pp.A)
        # Note: k_ss does not depend on gamma in deterministic planner; reuse k_ss
        c_path_g, _ = bisection_on_c0(pp_g, k0, T, k_ss)
        r1_g, _ = yield_series_r1_r10(pp_g, c_path_g)
        r1_dict[g] = r1_g
        ax2.plot(r1_g, label=f"γ={g}")
    ax2.axhline(r_star, ls="--", lw=1, color="k", label="steady state")
    ax2.set_title("1-year yield: comparative statics in γ")
    ax2.set_xlabel("t0")
    ax2.set_ylabel("r1")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(DESKTOP / "ck_yield_1y_comparative_gamma.png", dpi=200)

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    for g in gammas:
        pp_g = PlanningProblem(gamma=g, beta=pp.beta, delta=pp.delta, alpha=pp.alpha, A=pp.A)
        c_path_g, _ = bisection_on_c0(pp_g, k0, T, k_ss)
        _, r10_g = yield_series_r1_r10(pp_g, c_path_g)
        r10_dict[g] = r10_g
        ax3.plot(r10_g, label=f"γ={g}")
    ax3.axhline(r_star, ls="--", lw=1, color="k", label="steady state")
    ax3.set_title("10-year yield: comparative statics in γ")
    ax3.set_xlabel("t0")
    ax3.set_ylabel("r10")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(DESKTOP / "ck_yield_10y_comparative_gamma.png", dpi=200)

    # ---- (Optional) Figure 4: Yield curves from different t0 snapshots ----
    #   (As in your original approach: show q_{t0}^t and the yields by horizon)
    for t0_snap in [0, 20]:
        q_snap = q_generic(pp, t0_snap, c_path)
        y_snap = yields_from_q(q_snap)
        fig_snap, (axq, axy) = plt.subplots(1, 2, figsize=(10, 4))
        axq.plot(np.arange(t0_snap, t0_snap + len(q_snap)), q_snap)
        axq.set_title(f"Arrow–Debreu Prices, t0={t0_snap}")
        axq.set_xlabel("t")
        axq.set_ylabel(r"$q_{t0}^t$")

        axy.plot(np.arange(1, 1+len(y_snap)), y_snap)
        axy.axhline(r_star, ls="--", lw=1, color="k")
        axy.set_title(f"Zero-coupon yields by maturity, t0={t0_snap}")
        axy.set_xlabel("maturity n")
        axy.set_ylabel(r"$y_n(t0)$")
        fig_snap.tight_layout()
        fig_snap.savefig(DESKTOP / f"ck_yield_curve_snapshot_t0_{t0_snap}.png", dpi=200)

    # ---- Table: selected dates + steady-state check (baseline gamma=2) ----
    select_t0 = [0, 5, 10, 25, 50]
    table_df = pd.DataFrame({
        "t0": select_t0 + ["mean last 20"],
        "r1": [r1[t] for t in select_t0] + [np.nanmean(r1[-20:])],
        "r10": [r10[t] for t in select_t0] + [np.nanmean(r10[-20:])]
    })
    table_path = DESKTOP / "ck_yields_table_baseline_gamma2.csv"
    table_df.to_csv(table_path, index=False)

    # ---- (Optional) full time series CSV (baseline) ----
    full_series = pd.DataFrame({
        "t": np.arange(T+1),
        "k_t": k_path,
        "c_t": c_path,
        "r1_t": r1,
        "r10_t": r10
    })
    full_series_path = DESKTOP / "ck_baseline_transition_series.csv"
    full_series.to_csv(full_series_path, index=False)

    # Console summary
    print("Saved to Desktop:")
    print(" - ck_baseline_yields_gamma2.png")
    print(" - ck_yield_1y_comparative_gamma.png")
    print(" - ck_yield_10y_comparative_gamma.png")
    print(" - ck_yield_curve_snapshot_t0_0.png")
    print(" - ck_yield_curve_snapshot_t0_20.png")
    print(f" - {table_path.name}")
    print(f" - {full_series_path.name}")
    print(f"Steady-state real rate r* = {r_star:.5f} (~{100*r_star:.2f}%)")
