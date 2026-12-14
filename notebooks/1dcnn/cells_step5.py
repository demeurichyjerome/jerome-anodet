# Step 5: hyperparameter experiments with synthetic faults (L12) and 5-fold CV; values chosen by hand from plots (09b)

md(r"""
# 6. Choosing the hyperparameters without touching the test packs

**Problem.** We want to choose by detection quality, but all training packs are healthy and the test packs must stay
untouched.

**Solution (L12, physics-informed augmentation).** In each validation pack we add an extra, slowly growing resistance
(0 → 20 mΩ over the 100 cycles) to one random cell. This mimics a faster-aging cell.

**Protocol (NB 09b).** 5-fold CV; one design choice per experiment; the best value is read from the plot and
**entered by hand**. Metrics: **AP** (threshold-free, L9) and the **first alarm** of the faulty packs (threshold =
highest score of the clean packs). If two values overlap within the error bars, we take the simpler model.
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
## 6.1 Experiment 1: window length L
""")
code(r"""
CANDIDATES = [5, 10, 20, 40]         # <- SET HERE: window lengths to compare
exp_window = run_candidates({f"L = {L}": dict(BASE_CONFIG, window=L, dropout=0.0) for L in CANDIDATES})
plot_experiment(exp_window, "Experiment 1: window length")
""")
md(r"""
**What we see:** AP is the same for all windows within the error bars (about 0.89–0.90). L = 10 gives the earliest
first alarm; L = 5 is slightly worse (too short to see the last current step). → **L = 10**.
""")
code(r"""
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10
""")

md(r"""
## 6.2 Experiment 2: kernel size k × depth d

Together they set the receptive field (L9): (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.
""")
code(r"""
CANDIDATES = [(3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size k, depth d) to compare
exp_kl = run_candidates({f"k={k}, d={d}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, depth=d, dropout=0.0)
                         for k, d in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size k x depth d")
""")
md(r"""
**What we see:** AP is the same within the error bars. (5, 3) gives the earliest first alarm and trains about 4×
faster than (5, 5); its receptive field of 13 already covers the window of 10, more reach only sees padding.
→ **k = 5, d = 3**.
""")
code(r"""
# ===== ENTER BY HAND: best kernel size k and depth d from the plot above =====
CHOSEN_KERNEL, CHOSEN_DEPTH = 5, 3
""")

md(r"""
## 6.3 Experiment 3: number of filters
""")
code(r"""
CANDIDATES = [8, 16, 32]             # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   depth=CHOSEN_DEPTH, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")
""")
md(r"""
**What we see:** 8 filters are clearly worse. 16 and 32 filters are the same within the error bars; 32 is more stable
over the folds but slower. → **16 filters** (simpler model, NB 09b).
""")
code(r"""
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 16
""")

code(r"""
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
print("final configuration:", FINAL_CONFIG, "| receptive field:", receptive_field(FINAL_CONFIG))
""")
md(r"""
## 6.4 Accepted design changes, step by step

The result after every accepted change (style of L10), from the start configuration to the final CNN. The last point
changes the **threshold** instead of the CNN: a threshold per age instead of one for all cycles.
""")
code(r"""
steps = {"start\n(section 4)": BASE_CONFIG,
         f"window {CHOSEN_WINDOW}": dict(BASE_CONFIG, window=CHOSEN_WINDOW),
         f"k = {CHOSEN_KERNEL},\nd = {CHOSEN_DEPTH}": dict(BASE_CONFIG, window=CHOSEN_WINDOW,
                                                                  kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH),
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
**What we see:** the architecture changes move AP and first alarm only within the error bars. The big step (first
alarm 63 → 11) comes from the per-age threshold. Section 7 builds this threshold properly.

## 6.5 Robustness over seeds

L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (other start weights and
batch order; same folds and synthetic fault).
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
**What we see:** the 3 seeds lie close together (AP 0.900 ± 0.003, about ten times less spread than over the folds).
The choices above do not depend on luck with the start weights.

**Limitation:** the synthetic fault size (20 mΩ) is close to the real anomaly, and it only adds resistance, no
capacity loss.
""")
