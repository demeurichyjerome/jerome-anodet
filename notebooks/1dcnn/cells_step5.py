# Step 5: hyperparameter search with synthetic faults (L12) and 5-fold CV, one change at a time (09b)

md(r"""
# 6. Choosing the hyperparameters without touching the test packs

**Problem.** We want to choose window, kernel, depth, filters and smoothing by *detection* quality (L9: a better
RMSE is not automatically a better detector). But all train_val packs are healthy, and the test packs must stay
untouched until the end, otherwise our results are optimistic (data leakage).

**Solution from L12 (physics-informed augmentation).** We build an artificial fault into one random cell of each
validation pack, based on the equivalent-circuit model $V = \mathrm{OCV} - I \cdot R$. A faster-aging cell has an
extra resistance $\Delta R$ that grows over the cycles:

$$V_\text{fault}(t) = V(t) - \Delta R(\text{cycle}) \cdot I(t-1), \qquad \Delta R(\text{cycle}) = \Delta R_\text{max} \cdot \frac{\text{cycle}}{99}$$

($I(t-1)$ because the voltage reacts one time step after the current, plot 2(d).) The fault only changes the
*measured* voltage, the CNN prediction stays the same.

**Metrics** on the 2 clean (label 0) and the same 2 faulty validation packs (label 1), for every fold:
- **AP** (average precision) over all pack-cycles, threshold-free, as in 07a/09a. The fault grows from 0, so early
  faulty cycles cannot be detected and AP < 1 even for a perfect method; a random score gives AP ≈ 0.5.
- **First alarm** of the faulty packs with the P99 threshold of the clean packs (100 = never).

**Smoothing** (05a `moving_mean_backward`): the mean pack score over the last $S$ cycles, only past cycles.

**Protocol (09b).** 5-fold CV over the 10 train_val packs. Start from the configuration of the hyperparameter cell,
change **one** design choice at a time, keep the value with the best mean AP, then go to the next choice.
Dropout was already tested in 4.3 and stays at 0.

*Runtime:* about 35 trainings. A few minutes on a Colab GPU, about 15–25 minutes on a CPU. Set
`HP["run_sweep"] = False` to skip it.
""")
code(r"""
from sklearn.metrics import average_precision_score


def inject_fault(V, I, packs, fault_cells, delta_r_max=HP["delta_r_max"]):
    # copy of V[packs] where cell fault_cells[i] of pack i gets a growing extra resistance
    Vf = V[packs].copy()
    I_prev = np.concatenate([np.zeros_like(I[packs][:, :, :1]), I[packs][:, :, :-1]], axis=2)   # I(t-1)
    delta_r = delta_r_max * np.arange(V.shape[1]) / (V.shape[1] - 1)                          # per cycle
    for i, cell in enumerate(fault_cells):
        Vf[i, :, :, cell] -= delta_r[:, None] * I_prev[i]
    return Vf


def moving_mean_backward(score, S):
    # causal moving mean over the last S cycles along the last axis; S = 1: unchanged
    if S <= 1:
        return score
    c = np.cumsum(np.pad(score, [(0, 0)] * (score.ndim - 1) + [(S, 0)]), axis=-1)
    n_avail = np.minimum(np.arange(1, score.shape[-1] + 1), S)       # fewer cycles available at the start
    return (c[..., S:] - c[..., :-S]) / n_avail


def evaluate(clean, faulty, S=1):
    # clean, faulty: pack scores (packs, cycles). Returns AP and mean first alarm of the faulty packs
    c, f = moving_mean_backward(clean, S), moving_mean_backward(faulty, S)
    ap = average_precision_score(np.r_[np.zeros(c.size), np.ones(f.size)], np.r_[c.ravel(), f.ravel()])
    thr = np.percentile(c, HP["threshold_percentile"])
    alarms = [first_alarm(s, thr) for s in f]
    return {"AP": ap, "first_alarm": np.mean([n_cycles if a is None else a for a in alarms])}


def train_fold(config, fold, seed=SEED):
    # train on the 8 training packs of a fold, return the model and the clean / faulty validation pack scores
    tr, va = folds[fold]
    L = config["window"]
    Xr_tr, yr_tr = training_rows(cnn_inputs(I_trv, tr, L), cell_targets(V_trv, tr), I_trv, tr)
    Xr_va, yr_va = training_rows(cnn_inputs(I_trv, va, L), cell_targets(V_trv, va), I_trv, va)
    out = train_cnn(config, Xr_tr, yr_tr, Xr_va, yr_va, seed=seed)
    vhat = cnn_predict(out, I_trv, va)[..., None]
    fault_cells = np.random.default_rng(SEED + fold).integers(0, n_cells, size=len(va))
    V_f = inject_fault(V_trv, I_trv, va, fault_cells)
    clean, _ = pack_scores(cell_scores(cell_targets(V_trv, va) - vhat))
    faulty, _ = pack_scores(cell_scores(V_f[:, :, T_START:, :] * 1000.0 - vhat))
    return {"model_out": out, "clean": clean, "faulty": faulty, **evaluate(clean, faulty)}


def mean_std(results, key):
    v = np.array([r[key] for r in results])
    return v.mean(), v.std()
""")
code(r"""
def config_with(config, name, value):
    c = dict(config)
    if name == "kernel_layers":
        c["kernel"], c["layers"] = value
    else:
        c[name] = value
    return c


cache, sweep_log = {}, []          # cache: configuration -> results of the 5 folds
best_config = dict(BASE_CONFIG, dropout=0.0)
if HP["run_sweep"]:
    t0 = time.time()
    for name, values in HP["sweep"]:
        rows = []
        for value in values:
            cfg = config_with(best_config, name, value)
            key = tuple(sorted(cfg.items()))
            if key not in cache:                                   # the current best was already trained
                cache[key] = [train_fold(cfg, f) for f in range(N_FOLDS)]
            ap, fa = mean_std(cache[key], "AP"), mean_std(cache[key], "first_alarm")
            rows.append((value, ap, fa, cfg))
            print(f"{name:>13s} = {str(value):<7s} AP {ap[0]:.3f} ± {ap[1]:.3f}   first alarm {fa[0]:5.1f} ± {fa[1]:4.1f}"
                  f"   ({time.time() - t0:.0f} s)")
        best = max(rows, key=lambda r: r[1][0])
        best_config = best[3]
        sweep_log.append((name, rows, best[0]))
        print(f"   -> keep {name} = {best[0]}\n")
else:
    best_config = HP["chosen_in_our_run"] or best_config
    cache[tuple(sorted(best_config.items()))] = [train_fold(best_config, f) for f in range(N_FOLDS)]
best_results = cache[tuple(sorted(best_config.items()))]

# smoothing: evaluated on the already computed scores of the chosen configuration, no new training
smooth = {S: [evaluate(r["clean"], r["faulty"], S) for r in best_results] for S in HP["smoothing_grid"]}
S_BEST = max(HP["smoothing_grid"], key=lambda S: mean_std(smooth[S], "AP")[0])
print("chosen configuration:", best_config, "| smoothing S =", S_BEST)
""")

md(r"""
## Key plot: effect of each design choice

**Why this plot?** As `present_sweep` in 09b: for every design choice the mean AP ± std over the 5 folds (top) and the
mean first alarm of the synthetic fault (bottom). Green = the value that was kept. The last column is the smoothing
$S$, evaluated on the chosen CNN. Look at the size of the error bars before trusting a difference.
""")
code(r"""
panels = [(n, [(str(v), ap, fa) for v, ap, fa, _ in rows], str(kept)) for n, rows, kept in sweep_log]
panels.append(("smoothing S", [(str(S), mean_std(smooth[S], "AP"), mean_std(smooth[S], "first_alarm"))
                               for S in HP["smoothing_grid"]], str(S_BEST)))
fig, axes = plt.subplots(2, len(panels), figsize=(3.6 * len(panels), 6.5), sharey="row", squeeze=False)
for j, (name, rows, kept) in enumerate(panels):
    labels = [r[0] for r in rows]
    colors = ["tab:green" if r[0] == kept else "tab:blue" for r in rows]
    axes[0, j].bar(labels, [r[1][0] for r in rows], yerr=[r[1][1] for r in rows], color=colors, capsize=4)
    axes[1, j].bar(labels, [r[2][0] for r in rows], yerr=[r[2][1] for r in rows], color=colors, capsize=4)
    axes[0, j].set_title(name); axes[1, j].set_xlabel(name)
axes[0, 0].set_ylabel("AP (synthetic fault)"); axes[1, 0].set_ylabel("First alarm cycle")
axes[0, 0].set_ylim(max(0.0, min(r[1][0] - r[1][1] for _, rows, _ in panels for r in rows) - 0.05), 1.0)
plt.suptitle("One change at a time (green = kept), mean ± std over 5 folds")
plt.tight_layout()
plt.show()
""")
md(r"""
## Think
- Which design choice changes the result most? Is any difference larger than the error bars?
- Does a longer window help? Compare with the receptive field of the chosen kernel × depth.
- Did larger models (more filters, more layers) detect *better*, or only predict better (L9)?
- Smoothing: does it raise AP? Does it delay the first alarm, or make it earlier (fewer false alarms allow a lower
  threshold)?
- Limitation: $\Delta R_\text{max}$ = 20 mΩ was chosen so that the size is similar to the real anomaly seen in the
  exploration, which uses a little knowledge of the test data. The real fault also has a capacity effect that the
  synthetic one does not have.
""")
