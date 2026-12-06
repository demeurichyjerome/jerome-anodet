# Step 3b: with vs. without dropout (same layout as the lecture slide: error curve and loss curve per setting)

md(r"""
## 4.3 Does dropout help? Training with and without dropout

**Dropout (L9).** During training, every output of a convolution is set to 0 with probability $p$, and a different
random subset in every mini-batch. The network cannot rely on single filters and has to learn redundant features.
This acts as regularisation against **overfitting**: the typical sign of overfitting is that the training loss keeps
falling while the validation loss stops falling or rises again (the gap between the curves grows).
At prediction time dropout is switched off (`model.eval()`).

**Experiment:** we train the same CNN twice, all other hyperparameters equal, same seed:
once with `dropout = 0` and once with `dropout = HP["dropout_compare"]`. Only one thing changes (09b: one change at a
time). Note: we measure the training loss in evaluation mode (dropout off), so both curves are comparable.

## Key plot: learning curves with and without dropout

Left: RMSE in mV per epoch (our counterpart of the accuracy curve; lower is better). Right: MSE loss
(standardized target). Top: without dropout, bottom: with dropout.
""")
code(r"""
# ===== SET HERE: dropout value to compare with "no dropout" =====
HP["dropout_compare"] = 0.2

dropout_runs = {}
for p in [0.0, HP["dropout_compare"]]:
    config = dict(BASE_CONFIG, dropout=p)
    t0 = time.time()
    dropout_runs[p] = train_cnn(config, Xr_train, yr_train, Xr_val, yr_val)
    h = dropout_runs[p]["history"]
    best = int(np.argmin(h["val"]))
    print(f"dropout {p:.1f}: {len(h['val'])} epochs, best epoch {best}, "
          f"train RMSE {h['train_rmse_mV'][best]:.1f} mV, val RMSE {h['val_rmse_mV'][best]:.1f} mV "
          f"({time.time() - t0:.0f} s)")

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for row, (p, out) in enumerate(dropout_runs.items()):
    h = out["history"]
    best = int(np.argmin(h["val"]))
    for col, (key_tr, key_va, ylabel, title) in enumerate([
            ("train_rmse_mV", "val_rmse_mV", "RMSE [mV]", "model error (RMSE)"),
            ("train", "val", "MSE (standardized target)", "model loss")]):
        ax = axes[row, col]
        ax.plot(h[key_tr], "-.", label="train")
        ax.plot(h[key_va], "-", label="valid")
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{'Without' if p == 0 else 'With'} dropout (p = {p}): {title}", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
axes[1, 0].set_xlabel("Epoch"); axes[1, 1].set_xlabel("Epoch")
plt.tight_layout()
plt.show()
""")
md(r"""
## Think
- Without dropout: does the gap between train and valid grow over the epochs (overfitting), as on the lecture slide?
- With dropout: is the validation error lower, the same, or higher? Did the training need more epochs?
- Our model has only a few thousand parameters and 60 000 training samples. Is overfitting likely at all? What is
  the larger risk for our anomaly detector: a model that is too flexible, or one that is not flexible enough?
- We keep the dropout value that gives the lower validation error; the final choice is made together with the other
  hyperparameters by detection quality.
""")
