"""Figures of the paper (2-11) drawn from the result tree."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import ALL_OPTIMIZERS, DISPLAY_NAME, MAIN_INIT, MAIN_OPTIMIZERS, MAIN_SEED  # noqa: E402
from .load import load_history, select  # noqa: E402
from .profiles import performance_profiles  # noqa: E402

COLORS = {"Adam": "blue", "Adamax": "green", "Nadam": "orange", "RMSprop": "grey", "SGD": "red",
          "Adadelta": "brown", "Adagrad": "cyan", "FTRL": "pink"}
REFERENCE_DIR = Path(__file__).resolve().parents[2] / "data" / "lbfgs_curves"


def _label(opt):
    return DISPLAY_NAME.get(opt, opt)


def _find(df, dataset, arch, optimizer, hp, aug):
    rows = select(df, dataset=dataset, arch=arch, optimizer=optimizer, hp=hp, augmentation=aug,
                  seed=MAIN_SEED, init=MAIN_INIT, lbfgs_mode="")
    return rows.iloc[0] if len(rows) else None


def _loss_panel(ax, df, dataset, arch, hp, aug, optimizers, title=None, ylim=None):
    """Training loss vs epochs, with CPU time on the secondary x-axis (as in the paper)."""
    sec_per_epoch = []
    for opt in optimizers:
        run = _find(df, dataset, arch, opt, hp, aug)
        if run is None:
            continue
        hist = load_history(run["run_dir"])
        ax.plot(hist["epoch"], hist["loss"], color=COLORS[opt], linewidth=1.75, label=_label(opt))
        sec_per_epoch.append(run["mean_epoch_seconds"])
    ax.set_xlabel("Number of Epochs")
    ax.set_ylabel("Training Loss")
    ax.grid(linewidth=0.5)
    if ylim:
        ax.set_ylim(*ylim)
    if title:
        ax.set_title(title, fontsize=10)
    if sec_per_epoch:
        spe = float(np.mean(sec_per_epoch))
        top = ax.secondary_xaxis("top", functions=(lambda e: e * spe, lambda t: t / spe))
        top.set_xlabel("CPU Time (seconds)")
        ax.legend(fontsize=7)


def _grid_figure(df, panels, path, ncols, figsize_per=(4.2, 3.4)):
    """panels: list of dict(dataset, arch, hp, aug, optimizers, title)."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows), squeeze=False)
    for ax, p in zip(axes.flat, panels):
        _loss_panel(ax, df, p["dataset"], p["arch"], p["hp"], p["aug"], p["optimizers"], p.get("title"))
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig2_default(df, out):
    panels = [dict(dataset="ucmerced", arch="baseline", hp="default", aug=a, optimizers=ALL_OPTIMIZERS,
                   title=t) for a, t in ((False, "(a) W/out data augmentation"), (True, "(b) with data augmentation"))]
    return _grid_figure(df, panels, Path(out) / "fig2_default_hyperparameters.png", 2)


def fig4_tuned(df, out):
    panels = [dict(dataset="ucmerced", arch="baseline", hp="tuned", aug=a, optimizers=MAIN_OPTIMIZERS,
                   title=t) for a, t in ((False, "(a) W/out data augmentation"), (True, "(b) with data augmentation"))]
    return _grid_figure(df, panels, Path(out) / "fig4_tuned_hyperparameters.png", 2)


def _arch_figure(df, dataset, archs, out, name):
    panels = [dict(dataset=dataset, arch=a, hp=hp, aug=True, optimizers=MAIN_OPTIMIZERS,
                   title=f"{a} - {hp} HP") for a in archs for hp in ("default", "tuned")]
    return _grid_figure(df, panels, Path(out) / name, 2)


def fig3_lbfgs(df, out, use_reference=False):
    """L-BFGS training loss for the two settings; from runs (if present) or the shipped reference curves."""
    settings = [("standard-legacyloss", "fig3a_relu_maxpool_dropout.csv", "(a) ReLU, MaxPooling, Dropout"),
                ("differentiable-legacyloss", "fig3b_silu_meanpool_nodropout_stride2.csv",
                 "(b) SiLU, no pooling, no Dropout, stride 2")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))
    drawn = False
    for ax, (mode, ref_file, title) in zip(axes, settings):
        curves = {}
        if not use_reference and len(df):
            for _, r in select(df, optimizer="LBFGS", lbfgs_mode=mode).iterrows():
                curves[(r["init"], str(r["seed"]))] = load_history(r["run_dir"])["loss"].to_numpy()
        if not curves and (REFERENCE_DIR / ref_file).exists():
            ref = pd.read_csv(REFERENCE_DIR / ref_file)
            for (init, seed), g in ref.groupby(["initializer", "seed"]):
                curves[(init, str(seed))] = g.sort_values("step")["train_loss"].to_numpy()
        for (init, seed), y in sorted(curves.items()):
            ax.plot(y, linewidth=1.4, label=f"{'LN' if init == 'lecun_normal' else 'GU'} {seed}")
            drawn = True
        ax.set_xlabel("Number of Steps")
        ax.set_ylabel("Training Loss")
        ax.set_title(title, fontsize=10)
        ax.grid(linewidth=0.5)
        ax.legend(ncol=5, fontsize=7)
    fig.tight_layout()
    Path(out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out) / "fig3_lbfgs.png")
    plt.close(fig)
    return drawn


def fig11_profiles(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    drawn = False
    for ax, (hp, title) in zip(axes, (("default", "(a) Default HP"), ("tuned", "(b) Tuned HP"))):
        prof = performance_profiles(df, hp)
        if prof.empty:
            ax.set_title(title + " (no complete problems)")
            continue
        for solver in prof.columns:
            ax.step(prof.index, prof[solver], where="post", color=COLORS[solver], linewidth=1.75,
                    label=_label(solver))
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel(r"$\sigma_s(\tau)$")
        ax.set_title(title, fontsize=10)
        ax.grid(linewidth=0.5)
        ax.legend(fontsize=7)
        drawn = True
    fig.tight_layout()
    Path(out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out) / "fig11_performance_profiles.png")
    plt.close(fig)
    return drawn


def make_all_figures(df: pd.DataFrame, out_dir) -> list:
    """Draw every figure for which results exist. Returns the list of figure names produced."""
    made = []
    if len(df):
        if fig2_default(df, out_dir):
            made.append("fig2")
        if fig4_tuned(df, out_dir):
            made.append("fig4")
        for ds, name_s, name_p, nums in (("ucmerced", "fig5_ucmerced_synthetic.png", "fig6_ucmerced_pretrained.png", ("5", "6")),
                                         ("cifar10", "fig7_cifar10_synthetic.png", "fig9_cifar10_pretrained.png", ("7", "9")),
                                         ("cifar100", "fig8_cifar100_synthetic.png", "fig10_cifar100_pretrained.png", ("8", "10"))):
            synth = ["wide", "deep", "deepwide"] if ds == "ucmerced" else ["baseline", "wide", "deep", "deepwide"]
            if select(df, dataset=ds).shape[0]:
                _arch_figure(df, ds, synth, out_dir, name_s)
                _arch_figure(df, ds, ["resnet50", "mobilenetv2"], out_dir, name_p)
                made += ["fig" + nums[0], "fig" + nums[1]]
        if fig11_profiles(df, out_dir):
            made.append("fig11")
    if fig3_lbfgs(df, out_dir):
        made.append("fig3")
    return made
