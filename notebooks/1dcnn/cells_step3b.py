# Step 3b: with vs. without dropout (same layout as the lecture slide: error curve and loss curve per setting)

md(r"""
## 4.3 Does dropout help?

Dropout (L9) switches off random neurons during training and acts against overfitting. We train the same CNN once
without dropout and once with dropout 0.2, everything else equal (one change at a time, NB 09b).

## Key plot: learning curves with and without dropout

Top: without, bottom: with dropout. Left: RMSE in mV (our counterpart of the accuracy curve, lower is better).
Right: MSE loss.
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
**What we see**
- Without dropout the validation RMSE reaches about 10 mV, and training and validation stay close: there is hardly any
  overfitting to prevent (small network, about 60 000 training windows).
- With dropout both curves lie on top of each other but at about 17 mV, clearly worse.
- **Decision: no dropout.**
""")
