"""Command line interface:  python -m tuning_pays_off <command> ...

  list                      sections of the study with their number of runs
  plan SECTION              print (or save with --json) the runs of a section
  run SECTION               execute the runs of a section (resumable, shardable)
  train                     execute one explicitly specified run
  download-ucmerced         fetch the UC Merced mirror used when the original host is unreachable
  params                    architecture parameter counts vs Table 2 (no TensorFlow needed)
  analyze                   build the tables and figures from the results directory
  select-tuned              best grid-search configuration per optimizer
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .config import ALL_ARCHS, ALL_OPTIMIZERS, DATASETS, INITIALIZERS, MAIN_INIT, MAIN_SEED, epochs_for
from .experiments import SECTIONS, get_runs
from .hparams import get_hparams
from .runs import make_run


def _parse_where(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _filter(runs, where):
    def ok(r):
        d = r.to_dict()
        return all(str(d.get(k)) == v for k, v in where.items())

    return [r for r in runs if ok(r)]


def _shard(runs, spec):
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    if not (0 <= i < n):
        raise SystemExit("--shard must be I/N with 0 <= I < N")
    return runs[i::n]


def _select_runs(args):
    runs = _filter(get_runs(args.section), _parse_where(args.where))
    runs = _shard(runs, args.shard)
    return runs[: args.limit] if args.limit else runs


def cmd_list(_):
    total = 0
    for name in SECTIONS:
        n = len(get_runs(name))
        print(f"{name:18s} {n:5d} runs")
        total += n
    print(f"{'all (deduplicated)':18s} {len(get_runs('all')):5d} runs")


def cmd_plan(args):
    runs = _select_runs(args)
    if args.json:
        Path(args.json).write_text(json.dumps([r.to_dict() for r in runs], indent=1))
        print(f"{len(runs)} runs written to {args.json}")
    else:
        for r in runs:
            print(r.key)
        print(f"-- {len(runs)} runs")


def _apply_source(args):
    if getattr(args, "ucmerced_source", None):
        os.environ["TUNING_PAYS_OFF_UCMERCED_SOURCE"] = args.ucmerced_source


def cmd_download_ucmerced(args):
    from .data import download_ucmerced_mirror

    print("Mirror stored at", download_ucmerced_mirror(args.data_dir))


def cmd_run(args):
    _apply_source(args)
    runs = _select_runs(args)
    if args.dry_run:
        for r in runs:
            print(r.key)
        print(f"-- {len(runs)} runs (dry run)")
        return 0
    from .train import execute

    failures = 0
    for i, r in enumerate(runs, 1):
        print(f"=== {i}/{len(runs)} ===")
        try:
            execute(r, data_dir=args.data_dir, results_dir=args.results_dir, smoke=args.smoke,
                    force=args.force, verbose=args.verbose)
        except Exception as exc:  # keep going: a failed run is retried at the next invocation
            failures += 1
            print(f"[FAIL] {r.key}: {exc!r}", file=sys.stderr)
    print(f"Finished: {len(runs) - failures} ok, {failures} failed")
    return 1 if failures else 0


def cmd_train(args):
    _apply_source(args)
    hp = args.hp
    hparams = get_hparams(args.optimizer, hp) if args.optimizer != "LBFGS" else {}
    epochs = args.epochs or epochs_for(args.dataset, args.arch, hp)
    run = make_run(args.dataset, args.arch, args.optimizer, hp, hparams, args.aug, epochs, seed=args.seed,
                   init=args.init, batch_size=args.batch_size, lbfgs_mode=args.lbfgs_mode, section="manual")
    from .train import execute

    execute(run, data_dir=args.data_dir, results_dir=args.results_dir, smoke=args.smoke, force=args.force,
            verbose=args.verbose)
    return 0


def cmd_params(_):
    from .arch import total_params
    from .reference import TABLE2

    print(f"{'architecture':12s} {'dataset':9s} {'ours [M]':>9s} {'paper [M]':>10s} {'diff':>7s}")
    for arch in ALL_ARCHS:
        for ds, info in DATASETS.items():
            ours = total_params(arch, ds, info["shape"], info["classes"]) / 1e6
            ref = TABLE2[arch][ds]
            print(f"{arch:12s} {ds:9s} {ours:9.2f} {ref:10.2f} {100 * (ours - ref) / ref:+6.1f}%")


def cmd_analyze(args):
    from .analysis import figures, tables
    from .analysis.load import load_runs

    df = load_runs(args.results_dir, smoke=args.smoke)
    out = Path(args.out_dir)
    print(f"{len(df)} completed runs found in {args.results_dir}")
    if len(df):
        for name, tab in (("table4_baseline_accuracy", tables.table4(df)),
                          ("table5_lbfgs", tables.table5(df)),
                          ("table7_8_accuracy", tables.accuracy_table(df)),
                          ("table9_multistart", tables.table9(df)),
                          ("multistart_poor_optimizers", tables.multistart_summary(df)),
                          ("grid_search_best", tables.grid_best(df))):
            tables.save_table(tab, out / "tables", name)
    made = figures.make_all_figures(df, out / "figures")
    print("figures:", ", ".join(made) if made else "none")
    print(f"outputs in {out}")


def cmd_select_tuned(args):
    from .analysis import tables
    from .analysis.load import load_runs

    best = tables.grid_best(load_runs(args.results_dir), top=args.top)
    print(tables.to_markdown(best) if len(best) else "No completed grid-search runs found.")


def build_parser():
    p = argparse.ArgumentParser(prog="tuning_pays_off", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common_io(sp):
        sp.add_argument("--data-dir", default="data", help="where datasets are stored/downloaded")
        sp.add_argument("--results-dir", default="results")
        sp.add_argument("--smoke", action="store_true", help="tiny data subset, 1 epoch (pipeline test)")
        sp.add_argument("--force", action="store_true", help="re-run even if results exist")
        sp.add_argument("--verbose", type=int, default=2, help="Keras verbosity")
        sp.add_argument("--ucmerced-source", choices=["auto", "tfds", "parquet"], default=None,
                        help="UC Merced source: tfds (original host), parquet (mirror, see download-ucmerced); "
                             "auto = parquet if downloaded else tfds")

    def selection(sp):
        sp.add_argument("section", help="|".join(list(SECTIONS) + ["all"]))
        sp.add_argument("--shard", help="I/N: run only the I-th of N interleaved shards (for job arrays)")
        sp.add_argument("--limit", type=int)
        sp.add_argument("--where", action="append", metavar="FIELD=VALUE",
                        help="keep only runs with this field value (repeatable), e.g. --where optimizer=Adam")

    sub.add_parser("list").set_defaults(fn=cmd_list)
    sp = sub.add_parser("plan")
    selection(sp)
    sp.add_argument("--json")
    sp.set_defaults(fn=cmd_plan)
    sp = sub.add_parser("run")
    selection(sp)
    common_io(sp)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("train", help="run one explicit configuration")
    common_io(sp)
    sp.add_argument("--dataset", choices=list(DATASETS), required=True)
    sp.add_argument("--arch", choices=ALL_ARCHS, default="baseline")
    sp.add_argument("--optimizer", choices=ALL_OPTIMIZERS + ["LBFGS"], required=True)
    sp.add_argument("--hp", choices=["default", "tuned"], default="default")
    sp.add_argument("--aug", action="store_true", help="use data augmentation")
    sp.add_argument("--seed", type=int, default=MAIN_SEED)
    sp.add_argument("--init", choices=INITIALIZERS, default=MAIN_INIT)
    sp.add_argument("--epochs", type=int)
    sp.add_argument("--batch-size", type=int, default=128)
    sp.add_argument("--lbfgs-mode", default="", help="standard|differentiable [+ -legacyloss] (LBFGS only)")
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("download-ucmerced", help="download the UC Merced mirror (if the original host is down)")
    sp.add_argument("--data-dir", default="data")
    sp.set_defaults(fn=cmd_download_ucmerced)

    sub.add_parser("params", help="parameter counts vs Table 2").set_defaults(fn=cmd_params)

    sp = sub.add_parser("analyze")
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--out-dir", default="results/analysis")
    sp.add_argument("--smoke", action="store_true")
    sp.set_defaults(fn=cmd_analyze)

    sp = sub.add_parser("select-tuned")
    sp.add_argument("--results-dir", default="results")
    sp.add_argument("--top", type=int, default=1)
    sp.set_defaults(fn=cmd_select_tuned)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args) or 0
