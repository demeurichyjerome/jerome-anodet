# Step 5: hyperparameter experiments with synthetic faults (L12) and 5-fold CV; values chosen by hand from plots (09b)

md(r"""
# 6. Choosing the hyperparameters without touching the test packs

**Problem.** We want to choose window, kernel, depth and filters by *detection* quality (L9: a better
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
- **First alarm** of the faulty packs with the threshold = highest score of the clean packs (100 = never).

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


def evaluate(c, f):
    # c, f: pack scores (packs, cycles) of the clean and faulty validation packs. Returns AP and mean first alarm
    ap = average_precision_score(np.r_[np.zeros(c.size), np.ones(f.size)], np.r_[c.ravel(), f.ravel()])
    thr = c.max()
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
    cut = early_stop_mask(I_trv, va)
    clean, _ = pack_scores(cell_scores(cell_targets(V_trv, va) - vhat), cut)
    faulty, _ = pack_scores(cell_scores(V_f[:, :, T_START:, :] * 1000.0 - vhat), cut)
    return {"model_out": out, "val_packs": va, "clean": clean, "faulty": faulty, **evaluate(clean, faulty)}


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
        ax.errorbar(labels, [v[0] for v in vals], yerr=[v[1] for v in vals], marker="o", capsize=4, color="tab:blue")
        for x, v in enumerate(vals):
            ax.annotate(f"{v[0]:.3f}" if vals is ap else f"{v[0]:.1f}", (x, v[0]), textcoords="offset points",
                        xytext=(8, 4), fontsize=9)
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.15)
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
md(r"""
**Our decision: kernel 5, 3 layers.** The AP of (5, 3) and (5, 5) is the same within the error bars, but (5, 3) gives
the earlier first alarm and trains about 4 times faster. Its receptive field ($1 + 3 \cdot 4 = 13$) already covers
the whole window of 10 steps; with 5 layers (receptive field 21) the extra reach only sees padding. So we take the
simpler model (rule from 09b: if two values are within the error bars, take the simpler one).
""")
code(r"""
# ===== ENTER BY HAND: best kernel size and number of layers from the plot above =====
CHOSEN_KERNEL, CHOSEN_LAYERS = 5, 3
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
smaller model is the safer choice, unless another number clearly differs.

**Our decision: 16 filters.** The AP of 16 and 32 filters is the same within the error bars, so we take the simpler
model (rule from 09b), which also trains about 3-4 times faster. 32 filters would give a more stable first alarm over the
folds (smaller error bar), which we mention as a trade-off in the discussion.
""")
code(r"""
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 16
""")

code(r"""
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, layers=CHOSEN_LAYERS,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
print("final configuration:", FINAL_CONFIG, "| receptive field:", receptive_field(FINAL_CONFIG))
""")
md(r"""
## 6.4 Accepted design changes, step by step

One plot for the slides (style of L10): the result after every accepted change, from the start configuration of section
4 to the final CNN. All points come from the cache, nothing is trained again.

The last point (right of the red line) does not change the CNN but the **threshold**: instead of one k from the clean
validation packs, a k per age (maximum in the sliding window of cycles $n-5 \dots n+4$, as in section 7). AP does not
depend on any threshold, so it only appears in the first-alarm panel.
""")
code(r"""
steps = {"start\n(section 4)": BASE_CONFIG,
         f"window {CHOSEN_WINDOW}": dict(BASE_CONFIG, window=CHOSEN_WINDOW),
         f"kernel {CHOSEN_KERNEL} x\n{CHOSEN_LAYERS} layers": dict(BASE_CONFIG, window=CHOSEN_WINDOW,
                                                                  kernel=CHOSEN_KERNEL, layers=CHOSEN_LAYERS),
         f"{CHOSEN_FILTERS} filters": FINAL_CONFIG}
step_results = run_candidates(steps)                                     # all from the cache


def first_alarm_per_age(r, half=5):
    # first alarm of the faulty validation packs with a threshold per cycle from the clean validation packs
    thr = np.array([r["clean"][:, max(0, n - half):n + half].max() for n in range(n_cycles)])
    alarms = [first_alarm(s, thr) for s in r["faulty"]]
    return np.mean([n_cycles if a is None else a for a in alarms])


per_age = np.array([first_alarm_per_age(r) for r in final_results])
print(f"per-age threshold: first alarm {per_age.mean():.1f} ± {per_age.std():.1f}")

labels = list(steps)
ap = np.array([mean_std(step_results[l], "AP") for l in labels])
fa = np.array([mean_std(step_results[l], "first_alarm") for l in labels] + [(per_age.mean(), per_age.std())])
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, vals, xl, ylabel in [(axes[0], ap, labels, "AP (synthetic fault), higher = better"),
                             (axes[1], fa, labels + ["threshold\nper age"], "First alarm cycle, lower = better")]:
    ax.errorbar(xl, vals[:, 0], yerr=vals[:, 1], marker="o", capsize=4, color="tab:blue")
    for x, v in enumerate(vals):
        ax.annotate(f"{v[0]:.3f}" if vals is ap else f"{v[0]:.1f}", (x, v[0]), textcoords="offset points",
                    xytext=(8, 4), fontsize=9)
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.12)
axes[1].axvline(len(labels) - 0.5, color="red", ls="--")
axes[1].text(len(labels) - 0.45, fa[:, 0].max(), "threshold", color="red", fontsize=9, va="top")
fig.suptitle("Accepted CNN design changes (mean ± std over 5 folds)")
plt.tight_layout(); save(fig, "step6_design_changes"); plt.show()
""")
md(r"""
**Read the plot:** the architecture changes move AP and first alarm only within the error bars. The big step comes from
the per-age threshold. This is the main message of Model 3: a good model of the healthy cell is needed, but *when* we
alarm is decided by how the threshold follows the aging.

## 6.5 Robustness over seeds

The lecturer's point in L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (the
seed changes the start weights and the batch order; folds and synthetic fault stay the same) and show every seed.
""")
code(r"""
SEEDS = [7, 42, 123]                 # <- SET HERE: seeds to compare (42 = SEED is already in the cache)
seed_results = {s: final_results if s == SEED else [train_fold(FINAL_CONFIG, f, seed=s) for f in range(N_FOLDS)]
                for s in SEEDS}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, key, ylabel in [(axes[0], "AP", "AP (synthetic fault)"), (axes[1], "first_alarm", "First alarm cycle")]:
    per_seed = np.array([mean_std(seed_results[s], key)[0] for s in SEEDS])
    for i, s in enumerate(SEEDS):
        ax.plot(i, per_seed[i], "o", ms=8, label=f"seed {s}")
    ax.errorbar(len(SEEDS), per_seed.mean(), yerr=per_seed.std(), fmt="o", color="k", capsize=5, label="mean ± SD")
    ax.set_xticks(range(len(SEEDS) + 1), [f"seed {s}" for s in SEEDS] + ["mean"])
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
    print(f"{key:12s}", "  ".join(f"seed {s}: {v:.3f}" for s, v in zip(SEEDS, per_seed)),
          f"| mean {per_seed.mean():.3f} ± {per_seed.std():.3f}")
fig.suptitle(f"Final CNN over {len(SEEDS)} seeds (each point: mean over 5 folds)")
plt.tight_layout(); save(fig, "step6_seeds"); plt.show()
""")
md(r"""
**Read the plot:** if the seeds lie close together compared with the differences between the candidates in 6.1-6.3,
the choices above do not depend on luck with the start weights.

## Think
- Which design choice changed the result most? Was any difference larger than the error bars?
- Limitation: $\Delta R_\text{max}$ = 20 mΩ was chosen so that the size is similar to the real anomaly seen in the
  exploration, which uses a little knowledge of the test data. The real fault also has a capacity effect that the
  synthetic one does not have.
""")
