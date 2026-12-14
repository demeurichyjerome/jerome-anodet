# Step 5 (healthy-only variant): hyperparameters chosen with 5-fold CV on healthy packs only; values chosen by hand (09b)

md(r"""
# 6. Choosing the hyperparameters with healthy data only

**Problem.** All training packs are healthy and the test packs must stay untouched, so we have no faulty data to
choose the hyperparameters.

**Idea.** A good detector gives **small and calm scores on healthy packs**: then the threshold can be low and an
anomaly is seen earlier. We therefore choose with two metrics on the held-out healthy validation packs (5-fold CV):
- **validation RMSE** of the voltage prediction in mV (as in NB 09b);
- **threshold level**: mean over the cycles of the per-age threshold built from the healthy validation scores (the
  same threshold as in section 7), in mV.

Both: lower = better. **Protocol (NB 09b):** one design choice per experiment; the best value is read from the plot and
**entered by hand**; if two values overlap within the error bars, we take the simpler model.
""")
code(r"""
HALF = 5                                               # per-age window: cycles n-5 ... n+4 (as in Model 1)


def per_age_threshold(scores, half=HALF):
    # scores: healthy pack scores (packs, cycles) -> threshold per cycle = max in the sliding window of cycles
    return np.array([scores[:, max(0, n - half):n + half].max() for n in range(scores.shape[1])])


def train_fold(config, fold, seed=SEED):
    # train on the 8 training packs of a fold; score the 2 healthy validation packs with this CNN
    tr, va = folds[fold]
    L = config["window"]
    Xr_tr, yr_tr = training_rows(cnn_inputs(I_trv, tr, L), cell_targets(V_trv, tr), I_trv, tr)
    Xr_va, yr_va = training_rows(cnn_inputs(I_trv, va, L), cell_targets(V_trv, va), I_trv, va)
    out = train_cnn(config, Xr_tr, yr_tr, Xr_va, yr_va, seed=seed)
    R = cell_targets(V_trv, va) - cnn_predict(out, I_trv, va)[..., None]
    cut = early_stop_mask(I_trv, va)
    scores, _ = pack_scores(cell_scores(R), cut)
    return {"model_out": out, "val_packs": va, "scores": scores,
            "rmse": rmse(R, ~cut), "thr": per_age_threshold(scores).mean()}


def mean_std(results, key):
    v = np.array([r[key] for r in results])
    return v.mean(), v.std()
""")
code(r"""
cache = {}                            # configuration -> results of the 5 folds


def run_candidates(configs):
    # configs: {label: config}. Trains every configuration on the 5 folds (or takes it from the cache).
    out, t0 = {}, time.time()
    for label, cfg in configs.items():
        key = tuple(sorted(cfg.items()))
        if key not in cache:
            cache[key] = [train_fold(cfg, f) for f in range(N_FOLDS)]
        out[label] = cache[key]
        e, t = mean_std(out[label], "rmse"), mean_std(out[label], "thr")
        print(f"{label.replace(chr(10), ' '):<16s} val RMSE {e[0]:5.1f} ± {e[1]:4.1f} mV   "
              f"threshold level {t[0]:5.1f} ± {t[1]:4.1f} mV   ({time.time() - t0:.0f} s)")
    return out


def plot_metrics(axes, labels, results):
    for ax, key, ylabel in [(axes[0], "rmse", "Validation RMSE [mV], lower = better"),
                            (axes[1], "thr", "Threshold level [mV], lower = better")]:
        vals = np.array([mean_std(results[l], key) for l in labels])
        ax.errorbar(labels, vals[:, 0], yerr=vals[:, 1], marker="o", capsize=4, color="tab:blue")
        for x, v in enumerate(vals):
            ax.annotate(f"{v[0]:.1f}", (x, v[0]), textcoords="offset points", xytext=(8, 4), fontsize=9)
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.15)


def plot_experiment(results, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    plot_metrics(axes, list(results), results)
    fig.suptitle(f"{title} (mean ± std over 5 folds)")
    plt.tight_layout()
    plt.show()
""")

md(r"""
## 6.1 Experiment 1: window length L
""")
code(r"""
CANDIDATES = [5, 10, 20, 40]         # <- SET HERE: window lengths to compare
exp_window = run_candidates({f"L = {L}": dict(BASE_CONFIG, window=L, dropout=0.0) for L in CANDIDATES})
plot_experiment(exp_window, "Experiment 1: window length")
""")
md(r"""
**What we see:** all four windows are close. L = 10 has the lowest validation RMSE (11.0 ± 2.4 mV) and the lowest threshold level (18.9 ± 4.4 mV); L = 5, 20 and 40 lie between 11.3 and 11.8 mV and 19.4 to 19.9 mV. The error bars overlap, so the window is not critical. A longer window brings no gain and costs training time (L = 40 took about 6 times longer than L = 5). We take **L = 10**.
""")
code(r"""
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10
""")

md(r"""
## 6.2 Experiment 2: kernel size k × depth d

Together they set the receptive field (L9): (3, 1) → 3, (5, 1) → 5, (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.
The candidates are sorted by receptive field; d = 1 (a single conv layer) tests whether depth is needed at all.
""")
code(r"""
CANDIDATES = [(3, 1), (5, 1), (3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size k, depth d) to compare
exp_kl = run_candidates({f"k={k}, d={d}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, depth=d, dropout=0.0)
                         for k, d in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size k x depth d")
""")
md(r"""
**What we see:** a single conv layer is clearly worse: d = 1 gives RMSE 14.4 (k = 3) and 12.9 mV (k = 5) and threshold levels of 22.2 and 21.3 mV. From d = 3 on the designs are practically equal: RMSE 11.1, 11.0 and 10.9 mV, threshold level 19.0, 18.9 and 19.2 mV, all well inside the error bars. So depth helps, but a receptive field larger than 7 does not, because the voltage mainly reacts to the last few current steps. Following the "simplest model that is as good" rule (NB 09b) we take **k = 3, d = 3** (receptive field 7, about 1,750 parameters).
""")
code(r"""
# ===== ENTER BY HAND: best kernel size k and depth d from the plot above =====
CHOSEN_KERNEL, CHOSEN_DEPTH = 3, 3
""")

md(r"""
## 6.3 Experiment 3: number of filters
""")
code(r"""
CANDIDATES = [8, 16, 32, 64]         # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   depth=CHOSEN_DEPTH, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")
""")
md(r"""
**What we see:** more filters lower the prediction error step by step: RMSE 13.7 (8), 11.1 (16), 10.6 (32) and 9.5 mV (64). The threshold level does not follow all the way: 20.9, 19.0, 18.3 and 18.9 mV. 64 filters predicts healthy packs more precisely, but its highest healthy scores are not lower, so the threshold does not drop any more, and it has about 4 times the parameters of 32 and trains about 1.7 times as long. 32 filters is the best on the threshold level and has a small spread (± 1.4 mV RMSE, ± 2.6 mV threshold). We take **32 filters**.
""")
code(r"""
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 32
""")

code(r"""
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
print("final configuration:", FINAL_CONFIG, "| receptive field:", receptive_field(FINAL_CONFIG))
""")
md(r"""
## 6.4 Accepted design changes, step by step

The result after every accepted change (style of L10), from the start configuration to the final CNN.
""")
code(r"""
steps = {"start\n(section 4)": BASE_CONFIG,
         f"window {CHOSEN_WINDOW}": dict(BASE_CONFIG, window=CHOSEN_WINDOW),
         f"k = {CHOSEN_KERNEL},\nd = {CHOSEN_DEPTH}": dict(BASE_CONFIG, window=CHOSEN_WINDOW,
                                                         kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH),
         f"{CHOSEN_FILTERS} filters": FINAL_CONFIG}
step_results = run_candidates(steps)                                     # all from the cache
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_metrics(axes, list(steps), step_results)
fig.suptitle("Accepted CNN design changes (mean ± std over 5 folds)")
plt.tight_layout(); save(fig, "step6_design_changes"); plt.show()

# the same as a table (style of NB 06b)
pd.DataFrame({"val RMSE [mV]": [f"{mean_std(r, 'rmse')[0]:.1f} ± {mean_std(r, 'rmse')[1]:.1f}" for r in step_results.values()],
              "threshold level [mV]": [f"{mean_std(r, 'thr')[0]:.1f} ± {mean_std(r, 'thr')[1]:.1f}" for r in step_results.values()]},
             index=[k.replace("\n", " ") for k in step_results])
""")
md(r"""
**What we see:** every accepted change helps a little: the validation RMSE goes from 11.8 (start) to 11.0 (window 10), 11.1 (k = 3, d = 3, same error with a smaller model and less spread) and 10.6 mV (32 filters); the threshold level from 19.8 to 18.3 mV. In total about 1 mV lower, inside the fold spread. The start configuration was already a reasonable design; tuning makes the CNN a bit more precise and more stable over the folds, not fundamentally different.

## 6.5 Robustness over seeds

L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (other start weights and
batch order; same folds).
""")
code(r"""
SEEDS = [7, 42, 123]                 # <- SET HERE: seeds to compare (42 = SEED is already in the cache)
seed_results = {s: final_results if s == SEED else [train_fold(FINAL_CONFIG, f, seed=s) for f in range(N_FOLDS)]
                for s in SEEDS}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, key, ylabel in [(axes[0], "rmse", "Validation RMSE [mV]"), (axes[1], "thr", "Threshold level [mV]")]:
    per_seed = np.array([mean_std(seed_results[s], key)[0] for s in SEEDS])
    for i, s in enumerate(SEEDS):
        ax.plot(i, per_seed[i], "o", ms=8, label=f"seed {s}")
    ax.errorbar(len(SEEDS), per_seed.mean(), yerr=per_seed.std(), fmt="o", color="k", capsize=5, label="mean ± SD")
    ax.set_xticks(range(len(SEEDS) + 1), [f"seed {s}" for s in SEEDS] + ["mean"])
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
    print(f"{key:5s}", "  ".join(f"seed {s}: {v:.2f}" for s, v in zip(SEEDS, per_seed)),
          f"| mean {per_seed.mean():.2f} ± {per_seed.std():.2f}")
fig.suptitle(f"Final CNN over {len(SEEDS)} seeds (each point: mean over 5 folds)")
plt.tight_layout(); save(fig, "step6_seeds"); plt.show()
""")
md(r"""
**What we see:** the three seeds (7, 42, 123) give validation RMSE 9.89, 10.59 and 10.14 mV (mean 10.21 ± 0.29 mV) and threshold level 18.76, 18.31 and 18.52 mV (mean 18.53 ± 0.18 mV). The spread over seeds is much smaller than the spread over folds (± 1.4 and ± 2.6 mV), so the result does not depend on a lucky start of the training.

**Limitation:** both metrics only look at healthy data. They assume that a real anomaly gives about the same residual
for all candidates; a very flexible model could also "explain away" a faulty cell, which these metrics cannot see.
""")
