"""Tables of the paper (4, 5, 7, 8, 9) and the grid-search / multistart summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ALL_ARCHS, ALL_OPTIMIZERS, MAIN_INIT, MAIN_OPTIMIZERS, MAIN_SEED, TABLE9_SEEDS
from .load import select

ACC = "best_test_accuracy"


def _pct(series):
    return series * 100.0


def _baseline(df):
    return select(df, dataset="ucmerced", arch="baseline", seed=MAIN_SEED, init=MAIN_INIT, lbfgs_mode="")


def table4(df: pd.DataFrame) -> pd.DataFrame:
    """Test accuracy (%) on the baseline problem: default, tuned and the difference."""
    b = _baseline(df)
    rows = {}
    for aug, label in ((False, "W/out DA"), (True, "With DA")):
        sub = select(b, augmentation=aug)
        for opt in ALL_OPTIMIZERS:
            d = sub[(sub.optimizer == opt) & (sub.hp == "default")]
            t = sub[(sub.optimizer == opt) & (sub.hp == "tuned")]
            dv = _pct(d[ACC]).iloc[0] if len(d) else np.nan
            tv = _pct(t[ACC]).iloc[0] if len(t) else np.nan
            rows[(label, "default", opt)] = dv
            rows[(label, "tuned", opt)] = tv
            rows[(label, "delta", opt)] = tv - dv
    s = pd.Series(rows)
    return s.unstack(level=2).reindex(columns=ALL_OPTIMIZERS).round(1)


def table5(df: pd.DataFrame) -> pd.DataFrame:
    """L-BFGS: final training loss and test accuracy per setting / initialiser / seed."""
    sub = df[df.optimizer == "LBFGS"] if "optimizer" in df else df
    cols = ["lbfgs_mode", "init", "seed", "final_train_loss", "final_test_accuracy", "failed", "n_function_evaluations"]
    out = sub[[c for c in cols if c in sub.columns]].copy()
    out["final_test_accuracy"] = _pct(out["final_test_accuracy"])
    return out.sort_values(["lbfgs_mode", "init", "seed"]).reset_index(drop=True)


def accuracy_table(df: pd.DataFrame, archs=ALL_ARCHS, datasets=("ucmerced", "cifar10", "cifar100")) -> pd.DataFrame:
    """Tables 7 / 8: test accuracy (%) per optimizer x dataset, columns (hp, architecture), with averages."""
    sub = select(df, seed=MAIN_SEED, init=MAIN_INIT, augmentation=True, lbfgs_mode="",
                 hp=["default", "tuned"], optimizer=MAIN_OPTIMIZERS, arch=list(archs), dataset=list(datasets))
    if sub.empty:
        return pd.DataFrame()
    sub = sub.assign(acc=_pct(sub[ACC]))
    piv = sub.pivot_table(index=["optimizer", "dataset"], columns=["hp", "arch"], values="acc", aggfunc="mean")
    piv = piv.reindex(columns=pd.MultiIndex.from_product([["default", "tuned"], list(archs)]))
    out = piv.copy()
    for hp in ("default", "tuned"):
        out[(hp, "Avg ARCH")] = piv[hp].mean(axis=1)
    frames = [out]
    for opt, g in out.groupby(level="optimizer"):
        avg = g.mean(axis=0).to_frame().T
        avg.index = pd.MultiIndex.from_tuples([(opt, "Avg DATA")], names=out.index.names)
        frames.append(avg)
    full = pd.concat(frames).sort_index(level=0, sort_remaining=False)
    return full.round(1)


def table9(df: pd.DataFrame) -> pd.DataFrame:
    """Multistart test: mean and standard deviation of the test accuracy over the five seeds."""
    sub = select(df, seed=list(TABLE9_SEEDS), augmentation=True, hp=["default", "tuned"], lbfgs_mode="")
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby(["optimizer", "dataset", "hp", "arch"])[ACC]
    out = pd.DataFrame({"mean": _pct(g.mean()), "std": _pct(g.std(ddof=0)), "n_seeds": g.count()})
    return out.round(3)


def multistart_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Best/worst accuracy and final loss of the multistart runs of the three poorest optimizers."""
    sub = select(df, dataset="ucmerced", arch="baseline", hp="default", augmentation=False, lbfgs_mode="",
                 optimizer=["Adadelta", "Adagrad", "FTRL"])
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby(["optimizer", "init"])
    return pd.DataFrame({"runs": g.size(), "best_acc_%": _pct(g[ACC].max()), "worst_acc_%": _pct(g[ACC].min()),
                         "min_final_loss": g["final_train_loss"].min(),
                         "max_final_loss": g["final_train_loss"].max()}).round(3)


def grid_best(df: pd.DataFrame, top: int = 1) -> pd.DataFrame:
    """Best grid-search configurations (by best test accuracy) per optimizer and augmentation setting."""
    sub = df[df.hp.str.startswith("grid-")] if "hp" in df and len(df) else df.iloc[0:0]
    if sub.empty:
        return pd.DataFrame()
    sub = sub.assign(acc=_pct(sub[ACC]))
    rows = []
    for (opt, aug), g in sub.groupby(["optimizer", "augmentation"]):
        for _, r in g.sort_values("acc", ascending=False).head(top).iterrows():
            rows.append({"optimizer": opt, "augmentation": aug, "acc_%": round(r["acc"], 2), "n_configs": len(g),
                         **json.loads(r["hparams_json"])})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    """Minimal GitHub-markdown rendering (avoids the optional `tabulate` dependency)."""
    flat = df.reset_index()
    flat.columns = [" / ".join(str(x) for x in c if str(x) != "") if isinstance(c, tuple) else str(c)
                    for c in flat.columns]
    header = "| " + " | ".join(flat.columns) + " |"
    sep = "|" + "|".join("---" for _ in flat.columns) + "|"
    body = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |"
            for row in flat.itertuples(index=False)]
    return "\n".join([header, sep] + body)


def save_table(df: pd.DataFrame, out_dir, name: str) -> None:
    if df is None or df.empty:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv")
    (out_dir / f"{name}.md").write_text(to_markdown(df) + "\n", encoding="utf-8")
