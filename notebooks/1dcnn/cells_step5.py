# Step 5: hyperparameter experiments with synthetic faults (L12) and 5-fold CV; values chosen by hand from plots (09b)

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

**Protocol (as in 09b).** 5-fold CV over the 10 train_val packs. We change **one** design choice per experiment.
After each experiment we **read the best value from the plot and enter it by hand** in the cell marked
"ENTER BY HAND"; the next experiment uses it. The candidate values are set at the top of each experiment cell.
Dropout was already tested in 4.3 and stays at 0.

**How to read the plots.** Top: mean AP ± std over the 5 folds (higher is better). Bottom: mean first alarm of the
synthetic fault (earlier is better). If two values are within each other's error bars, the difference is not
reliable; then we take the simpler (smaller, faster) model.

*Runtime:* every candidate = 5 trainings (one per fold), about 2 minutes on a CPU, less on a Colab GPU. Results are
kept in a cache, so a configuration is never trained twice.
""")
code(r"""
# ===== SET HERE: size of the synthetic fault =====
HP["delta_r_max"] = 0.020    # extra resistance of the faulty cell in the last cycle, in Ohm (20 mOhm)
""")
code(r"""
from sklearn.metrics import average_precision_score


def inject_fault(V, I, packs, fault_cells, delta_r_max=None):
    # copy of V[packs] where cell fault_cells[i] of pack i gets a growing extra resistance
    delta_r_max = HP["delta_r_max"] if delta_r_max is None else delta_r_max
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
cache = {}                            # configuration -> results of the 5 folds


def run_candidates(configs):
    # configs: {label: config}. Trains every configuration on the 5 folds (or takes it from the cache).
    out, t0 = {}, time.time()
    for label, cfg in configs.items():
        key = tuple(sorted(cfg.items()))
        if key not in cache:
            cache[key] = [train_fold(cfg, f) for f in range(N_FOLDS)]
        out[label] = cache[key]
        ap, fa = mean_std(out[label], "AP"), mean_std(out[label], "first_alarm")
        print(f"{label:<14s} AP {ap[0]:.3f} ± {ap[1]:.3f}   first alarm {fa[0]:5.1f} ± {fa[1]:4.1f}   ({time.time() - t0:.0f} s)")
    return out


def plot_experiment(results, title):
    # results: {label: list of fold results with keys "AP" and "first_alarm"}
    labels = list(results)
    ap = [mean_std(results[l], "AP") for l in labels]
    fa = [mean_std(results[l], "first_alarm") for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, vals, ylabel in [(axes[0], ap, "AP (synthetic fault), higher = better"),
                             (axes[1], fa, "First alarm cycle, lower = better")]:
        ax.bar(labels, [v[0] for v in vals], yerr=[v[1] for v in vals], capsize=5, color="tab:blue")
        for x, v in enumerate(vals):
            ax.text(x, v[0], f"{v[0]:.3f}" if vals is ap else f"{v[0]:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(max(0.0, min(v[0] - v[1] for v in ap) - 0.05), 1.0)
    fig.suptitle(f"{title} (mean ± std over 5 folds)")
    plt.tight_layout()
    plt.show()
""")

md(r"""
## 6.1 Experiment 1: window length $L$

How much current history does the CNN need? All other settings as in section 4
(kernel, layers, filters of section 4).
""")
code(r"""
CANDIDATES = [10, 20, 40]            # <- SET HERE: window lengths to compare
exp_window = run_candidates({f"L = {L}": dict(BASE_CONFIG, window=L, dropout=0.0) for L in CANDIDATES})
plot_experiment(exp_window, "Experiment 1: window length")
""")
md(r"""
**Read the plot:** which window has the highest AP? Is the difference larger than the error bars? A window longer
than the receptive field (here $1 + 3 \cdot 4 = 13$) cannot help, the oldest positions are never used.
""")
code(r"""
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10
""")

md(r"""
## 6.2 Experiment 2: kernel size × number of layers

Together they set the receptive field $1 + n\,(k-1)$: (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.
The window is the one chosen in experiment 1.
""")
code(r"""
CANDIDATES = [(3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size, layers) to compare
exp_kl = run_candidates({f"k={k}, n={n}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, layers=n, dropout=0.0)
                         for k, n in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size x layers")
""")
md(r"""
**Read the plot:** does a larger receptive field help detection? Compare it with the chosen window: if the receptive
field is longer than the window, the extra reach only sees the "at rest" padding.
""")
code(r"""
# ===== ENTER BY HAND: best kernel size and number of layers from the plot above =====
CHOSEN_KERNEL, CHOSEN_LAYERS = 5, 5
""")

md(r"""
## 6.3 Experiment 3: number of filters

More filters = more patterns the CNN can learn (capacity), but also more parameters.
""")
code(r"""
CANDIDATES = [8, 16, 32]             # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   layers=CHOSEN_LAYERS, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")
""")
md(r"""
**Read the plot:** does the larger model detect better, or only predict better (L9)? If the AP values overlap, the
smaller model is the safer choice.
""")
code(r"""
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 32
""")

md(r"""
## 6.4 Experiment 4: smoothing over cycles

No new training: we take the 5 trained CNNs of the chosen configuration and only change the post-processing, the
moving mean of the pack score over the last $S$ cycles. Smoothing removes cycle-to-cycle noise, but an alarm can only
come after a few high cycles (delay).
""")
code(r"""
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, layers=CHOSEN_LAYERS,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
CANDIDATES = [1, 3, 5, 10]           # <- SET HERE: smoothing windows S to compare (1 = none)
exp_smooth = {f"S = {S}": [evaluate(r["clean"], r["faulty"], S) for r in final_results] for S in CANDIDATES}
plot_experiment(exp_smooth, "Experiment 4: smoothing over S cycles")
""")
md(r"""
**Read the plot:** does smoothing raise AP? Does it delay the first alarm, or make it earlier (less noise on healthy
packs allows a lower threshold)?
""")
code(r"""
# ===== ENTER BY HAND: best smoothing S from the plot above =====
CHOSEN_S = 5

print("final configuration:", FINAL_CONFIG, "| smoothing S =", CHOSEN_S,
      "| receptive field:", receptive_field(FINAL_CONFIG))
""")
md(r"""
## Think
- Which design choice changed the result most? Was any difference larger than the error bars?
- Limitation: $\Delta R_\text{max}$ = 20 mΩ was chosen so that the size is similar to the real anomaly seen in the
  exploration, which uses a little knowledge of the test data. The real fault also has a capacity effect that the
  synthetic one does not have.
""")
