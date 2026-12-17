"""Todo 2.5 and Deliverable 2.1.1: tuning of the linear filter (reverse).

- Accepted hitch angle against the horizon N, for the two weightings, by bisection.
- Projections of X and Xf on the (theta, phi) and (p_y, phi) planes, for the two weightings.

Run from the project folder:  python experiments/linear_tuning.py
Figures are written to plots/.
"""

import dataclasses
import os

import matplotlib.pyplot as plt
import numpy as np

from tsf.filters import LinearFilter, default_tuning, linear_setup
from tsf.model import Truck

WIDTH, D, DS = 12.0, -1, 0.25  # corridor width (m), reverse, step (m)
NS = [5, 10, 15, 20, 30, 40, 60]  # horizons to try
WEIGHTINGS = {
    "Q = I, R = 1": (np.eye(3), np.eye(1)),
    "Q = diag(1, 100, 100), R = 1": (np.diag([1.0, 100.0, 100.0]), np.eye(1)),
}


def accepted_angle(flt, hi=np.deg2rad(60.0), tol=np.deg2rad(0.05)):
    """Largest phi such that the filter finds a plan from (p_y, theta, phi) = (0, 0, phi) with u_D = 0."""

    def ok(phi):
        flt.reset()
        return flt.solve(np.array([0.0, 0.0, 0.0, phi]), 0.0).ok  # xfull = (p_x, p_y, theta, phi)

    lo = 0.0
    if not ok(lo):
        return float("nan")
    if ok(hi):
        return hi
    while hi - lo > tol:  # bisection
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def plot_set(P, ax, **kwargs):
    """Plot a polytope with mpt4py, falling back to the default style if kwargs are not accepted."""
    try:
        P.plot(ax, **kwargs)
    except TypeError:
        P.plot(ax)


def main():
    os.makedirs("plots", exist_ok=True)
    p = Truck()
    base = default_tuning("linear", p)

    # --- Accepted hitch angle against N ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    print("| Weighting | N | Accepted hitch angle (deg) |")
    print("|---|---:|---:|")
    for name, (Q, R) in WEIGHTINGS.items():
        angles = []
        for N in NS:
            tuning = dataclasses.replace(base, N=N, Q=Q, R=R)
            flt = LinearFilter(p, WIDTH, D, DS, tuning=tuning)
            a = np.rad2deg(accepted_angle(flt))
            angles.append(a)
            print(f"| {name} | {N} | {a:.2f} |", flush=True)
        ax.plot(NS, angles, "o-", label=name)
    ax.axhline(30.0, color="gray", ls="--", lw=1, label="30 deg (angle bound and spec)")
    ax.set_xlabel("Horizon N (steps of 0.25 m)")
    ax.set_ylabel("Accepted hitch angle (deg)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plots/part2_accepted_angle.pdf")

    # --- Projections of X and Xf ----------------------------------------------------------
    for i, (name, (Q, R)) in enumerate(WEIGHTINGS.items()):
        tuning = dataclasses.replace(base, Q=Q, R=R)
        lin = linear_setup(p, WIDTH, D, DS, tuning=tuning)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, dims, xlabel in zip(axes, [(1, 2), (0, 2)], ["theta (rad)", "p_y (m)"]):
            plot_set(lin.X.projection(dims=dims), ax, color="lightgray", alpha=0.6)
            plot_set(lin.Xf.projection(dims=dims), ax, color="tab:blue", alpha=0.6)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("phi (rad)")
            ax.grid(alpha=0.3)
        fig.suptitle(f"X (gray) and Xf (blue), reverse, {name}")
        fig.tight_layout()
        fig.savefig(f"plots/part2_sets_weighting{i + 1}.pdf")

    print("Figures written to plots/part2_accepted_angle.pdf and plots/part2_sets_weighting1.pdf, 2.pdf")


if __name__ == "__main__":
    main()
