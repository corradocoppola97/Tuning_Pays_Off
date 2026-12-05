"""Success-rate performance profiles (Sect. 8.5, after Dolan & More 2002 and More & Wild 2009).

A problem p is solved by solver s with precision tau if
        f(w_{p,s}) <= f_L^p + tau * (f(w_p^0) - f_L^p),      f_L^p = min_s f(w_{p,s}),
and sigma_s(tau) is the fraction of problems solved. Fixed epoch budget => we count solved problems.
"""
import numpy as np
import pandas as pd

from ..config import ALL_ARCHS, MAIN_INIT, MAIN_OPTIMIZERS, MAIN_SEED
from .load import select

TAUS = np.logspace(-4, 0, 400)


def success_rates(final: pd.DataFrame, initial: pd.Series, taus=TAUS) -> pd.DataFrame:
    """final: problems x solvers final losses; initial: loss at the common starting point per problem.

    Returns a DataFrame (index = tau, columns = solvers) with the success rate sigma_s(tau).
    """
    f_l = final.min(axis=1)
    gap = (initial - f_l).clip(lower=0.0)
    out = {}
    for solver in final.columns:
        excess = (final[solver] - f_l)
        out[solver] = [float(np.mean((excess <= t * gap + 1e-12).to_numpy())) for t in taus]
    return pd.DataFrame(out, index=taus)


def problem_matrices(df: pd.DataFrame, hp: str, solvers=MAIN_OPTIMIZERS):
    """Final-loss matrix and initial-loss vector over the (dataset, arch) problems that are complete."""
    sub = select(df, hp=hp, seed=MAIN_SEED, init=MAIN_INIT, augmentation=True, lbfgs_mode="",
                 optimizer=list(solvers), arch=list(ALL_ARCHS))
    if sub.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    final = sub.pivot_table(index=["dataset", "arch"], columns="optimizer", values="final_train_loss")
    final = final.dropna()
    final = final.reindex(columns=[s for s in solvers if s in final.columns])
    initial = sub.groupby(["dataset", "arch"])["initial_loss"].mean().reindex(final.index)
    return final, initial


def performance_profiles(df: pd.DataFrame, hp: str, taus=TAUS) -> pd.DataFrame:
    final, initial = problem_matrices(df, hp)
    if final.empty:
        return pd.DataFrame()
    return success_rates(final, initial, taus)
