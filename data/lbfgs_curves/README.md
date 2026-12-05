Reference L-BFGS training-loss curves (Fig. 3 of the paper), extracted verbatim from the hard-coded
lists of the original scripts (available on the `legacy` branch).
Columns: `initializer, seed, step, train_loss`.

* `fig3a_relu_maxpool_dropout.csv` - ReLU, 2x2 max-pooling, dropout
* `fig3b_silu_meanpool_nodropout_stride2.csv` - SiLU, no pooling, no dropout, stride 2

These curves come from the original objective of the L-BFGS code, which starts at ~15.3 rather than at
ln(21) = 3.04 (see the docstring of `train_lbfgs` in `tuning_pays_off/lbfgs.py`).
`python -m tuning_pays_off run lbfgs-legacy` regenerates them; `run lbfgs` uses the standard
cross-entropy objective.
