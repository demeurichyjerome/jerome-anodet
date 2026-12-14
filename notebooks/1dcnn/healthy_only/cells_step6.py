# Step 6: final threshold (one k vs per age, margin read from a plot), test evaluation with the group functions

md(r"""
# 7. Final threshold, frozen before testing

Same frame as Model 0 and Model 1. Every training pack gets an honest healthy score from the fold where it was held
out. From these 10 packs we build two thresholds:
- **one k**: highest held-out score of all cycles × margin;
- **per age**: highest held-out score in a sliding window of 10 cycles around cycle n × margin.

An alarm is "score / k > 1". The test score is the mean of the 5 fold CNNs.
""")
code(r"""
HALF = 5                                               # sliding window: cycles n-5 ... n+4 (as in Model 1)


def window(n):
    return list(range(max(0, n - HALF), min(n_cycles, n + HALF)))


# held-out healthy scores of the 10 training packs, (10, cycles)
cv_scores = np.zeros((n_packs, n_cycles))
for r in final_results:
    cv_scores[r["val_packs"]] = r["scores"]


def thresholds(cv, per_age):
    # k per cycle (cycles,), before the margin
    if per_age:
        return np.array([cv[:, window(n)].max() for n in range(n_cycles)])
    return np.full(n_cycles, cv.max())
""")

md(r"""
## Key plot: false alarms vs. margin

How many false alarms would a new healthy pack get? Leave one pack out: the threshold is built from 9 packs and
applied to the 10th, for every pack and several margins.
""")
code(r"""
MARGINS = np.round(np.arange(1.0, 2.01, 0.1), 1)
fig, ax = plt.subplots(figsize=(7, 3.8))
for per_age, colour, name in [(False, DARK, "one k"), (True, TEAL, "per age")]:
    fa = []
    for m in MARGINS:
        alarms = [(cv_scores[p] > m * thresholds(np.delete(cv_scores, p, axis=0), per_age)).mean()
                  for p in range(n_packs)]
        fa.append(100 * np.mean(alarms))
    ax.plot(MARGINS, fa, "o-", color=colour, label=name)
ax.axhline(1, color=ORANGE, ls="--", label="1 % false alarms")
ax.set_xlabel("margin (threshold = margin x highest held-out score)")
ax.set_ylabel("held-out healthy cycles above k [%]")
ax.legend()
plt.tight_layout(); save(fig, "step7_margin"); plt.show()
""")
md(r"""
**What we see:** one k is already below 1 % without margin. Per age needs margin 1.2 to get below 1 %.
→ **margin 1.0 for one k, 1.2 per age** (entered by hand below).
""")
code(r"""
# ===== ENTER BY HAND: one margin per variant from the plot above =====
MARGIN_ONE = 1.0      # one k:   already at 1.0 clearly below 1 %
MARGIN_AGE = 1.2      # per age: 1.0 is above 1 %, 1.2 clearly below

k_one = MARGIN_ONE * thresholds(cv_scores, per_age=False)
k_age = MARGIN_AGE * thresholds(cv_scores, per_age=True)
""")

md(r"""
## Key plot: held-out healthy scores and the two thresholds
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cycles, cv_scores.T, color=GREY, lw=0.7, alpha=0.7)
ax.plot(cycles, k_one, color=DARK, ls="--", label=f"one k (margin {MARGIN_ONE})")
ax.plot(cycles, k_age, color=TEAL, lw=2, label=f"per age (margin {MARGIN_AGE})")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score [mV]"); ax.legend()
plt.tight_layout(); save(fig, "step7_thresholds"); plt.show()
""")
md(r"""
**What we see:** up to cycle 50 the healthy scores stay below about 15 mV and the per-age threshold follows them
closely. One k is set by a single outlier around cycle 80 and is far too high for young cycles. From cycle 70 the
per-age threshold is even higher than one k, where the healthy scores scatter most.
""")

md(r"""
# 8. Test: evaluation as in Model 0 and Model 1

Only now are the test packs used, once, with the frozen thresholds. The evaluation functions are copied unchanged
from the Model 0/1 notebooks: confusion matrix per pack, first alarm, AMOC.
""")
code(r"""
# test score: mean of the 5 fold CNNs, early-stop cycles = 0
cut_test = early_stop_mask(I_test, test_packs)
test_raw = np.mean([pack_scores(cell_scores(Y_test - cnn_predict(r["model_out"], I_test, test_packs)[..., None]),
                                cut_test)[0] for r in final_results], axis=0)
test_scores = {"CNN, one k": test_raw / k_one[None, :],          # normalized: alarm if > 1
               "CNN, per age": test_raw / k_age[None, :]}
""")
code(r"""
# ===== Reusable evaluation functions (copied unchanged from the Model 0 / Model 1 notebooks) =====
def first_alarms(scores, k):
    above = scores > k
    return np.where(above.any(axis=1), above.argmax(axis=1) + 1, scores.shape[1] + 1)


def amoc_point(scores, y_true, k):
    false_alarms = 100 * (scores[y_true == 0] > k).mean()
    mean_first = first_alarms(scores[y_true == 1], k).mean()
    return false_alarms, mean_first


def amoc_curve(scores, y_true):
    ks = np.unique(scores)
    ks = np.r_[ks, ks.max() + 1]
    points = [amoc_point(scores, y_true, k) for k in ks]
    curve = pd.DataFrame(points, columns=["false alarms [%]", "mean first alarm"])
    curve["k"] = ks
    return curve.sort_values(["false alarms [%]", "mean first alarm"]).reset_index(drop=True)


def first_alarm_at(curve, max_false_alarms):
    return curve.loc[curve["false alarms [%]"] <= max_false_alarms, "mean first alarm"].min()


def amoc_summary(scores, y_true, k):
    curve = amoc_curve(scores, y_true)
    false_alarms, mean_first = amoc_point(scores, y_true, k)
    return {"k": round(k, 1),
            "abnormal packs flagged": int((first_alarms(scores[y_true == 1], k) <= scores.shape[1]).sum()),
            "false alarms at k [%]": round(false_alarms, 1),
            "mean first alarm at k": mean_first,
            "mean first alarm, 0 % false alarms": first_alarm_at(curve, 0),
            "mean first alarm, <= 1 % false alarms": first_alarm_at(curve, 1)}


def plot_amoc(curves, operating_points=None, colours=None, x_max=10, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    for i, (label, curve) in enumerate(curves.items()):
        colour = colours[i] if colours else None
        best = curve.groupby("false alarms [%]")["mean first alarm"].min().cummin()
        line, = ax.step(best.index, best.values, where="post", color=colour, label=label)
        if operating_points and label in operating_points:
            ax.plot(*operating_points[label], "o", color=line.get_color(), ms=8, mec="k")
    ax.set_xlim(-0.2, x_max); ax.set_ylim(0, 105)
    ax.set_xlabel("false alarms: % of normal test cycles above k")
    ax.set_ylabel("mean first-alarm cycle (abnormal packs)")
    ax.legend(fontsize=9)
    return ax


def calculate_confusion_matrix(y_true, y_pred):
    y_true = np.array(y_true); y_pred = np.array(y_pred).astype(int)
    TP = np.sum((y_true == 1) & (y_pred == 1)); TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1)); FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN
""")
code(r"""
rows = []
for name, s in test_scores.items():
    TP, TN, FP, FN = calculate_confusion_matrix(y_test, s.max(axis=1) > 1)
    rows.append({"model": name, "TP": TP, "FN": FN, "FP": FP, "TN": TN,
                 "first alarm (abnormal packs)": list(first_alarms(s[y_test == 1], 1)),
                 **{k: v for k, v in amoc_summary(s, y_test, 1).items() if k != "k"}})
results = pd.DataFrame(rows)
results.round(1)
""")

md(r"""
## Key plot: test scores against the two thresholds, and AMOC curve

(a) The 10 test packs against the frozen thresholds. (b) AMOC: for every possible threshold, false alarms on normal
test cycles (x) vs. mean first alarm of the abnormal packs (y); the dot is our operating point.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ax = axes[0]
for i in range(len(test_packs)):
    ax.plot(cycles, test_raw[i], color=ORANGE if y_test[i] else GREY, lw=1, alpha=0.8)
ax.plot(cycles, k_one, color=DARK, ls="--", label=f"one k (margin {MARGIN_ONE})")
ax.plot(cycles, k_age, color=TEAL, lw=2, label=f"per age (margin {MARGIN_AGE})")
ax.plot([], [], color=ORANGE, label="abnormal test packs"); ax.plot([], [], color=GREY, label="normal test packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score [mV]"); ax.set_title("(a) Test packs", loc="left")
ax.legend()
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=[DARK, TEAL], ax=axes[1])
axes[1].set_title("(b) AMOC", loc="left")
plt.tight_layout(); save(fig, "step8_test_amoc"); plt.show()

# localization: worst cell (0-based) at the first alarm of each abnormal pack
worst_cell = np.mean([cell_scores(Y_test - cnn_predict(r["model_out"], I_test, test_packs)[..., None])
                      for r in final_results], axis=0).argmax(axis=2)
for i in np.where(y_test == 1)[0]:
    fa = first_alarms(test_scores["CNN, per age"][[i]], 1)[0]
    print(f"{names_test[i]}: first alarm cycle {fa}, worst cell {worst_cell[i, fa - 1] if fa <= n_cycles else '-'}")
""")
md(r"""
**What we see**
- All 5 abnormal packs are flagged, no normal pack (5 TP, 0 FP) with both thresholds.
- Per age the first alarms come at cycles 5–17 (mean about 11); one k only around cycles 60–100, because the
  abnormal packs reach the one-k line only late.
- (b) The per-age curve is below the one-k curve everywhere: at the same false-alarm rate it alarms earlier
  (≤ 1 % false alarms: about 6 vs. 30 cycles).
- The worst cell at every first alarm is cell 0, the right one.
""")

md(r"""
## Summary figure for the slides: ROC/PRC vs. AMOC
""")
code(r"""
from sklearn.metrics import roc_auc_score

rows = []
for name, s in test_scores.items():
    rows.append({"variant": name,
                 "AUROC per pack": roc_auc_score(y_test, s.max(axis=1)),
                 "AUROC per cycle": roc_auc_score(np.repeat(y_test, n_cycles), s.ravel()),
                 "first alarm at k": first_alarms(s[y_test == 1], 1).mean(),
                 "first alarm, <= 1 % false alarms": first_alarm_at(amoc_curve(s, y_test), 1)})
summary = pd.DataFrame(rows).set_index("variant").round(2)
display(summary)

fig, (ax_t, ax) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
ax_t.axis("off")
ax_t.set_title("ROC and PRC cannot rank our variants", loc="left", color=ORANGE, fontsize=14, fontweight="bold")
table = ax_t.table(cellText=summary.reset_index().values,
                   colLabels=["variant", "AUROC\nper pack", "AUROC\nper cycle", "first alarm\nat k", "first alarm\n≤ 1 % FA"],
                   loc="center", cellLoc="center")
table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2.2)
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=[GREY, TEAL], ax=ax)
ax.plot([], [], "o", color=DARK, label="operating point (k from cross-validation)")
ax.legend(fontsize=10)
ax.set_title("AMOC: earliness vs false alarms (Model 3: 1D-CNN)", fontweight="bold")
plt.tight_layout(); save(fig, "step8_summary_amoc"); plt.show()
""")
md(r"""
**What we see:** per pack both variants reach AUROC = 1, and per cycle they are almost equal, so ROC/PRC cannot rank
them. The AMOC shows the difference that matters: how early, at which false-alarm rate.
""")

md(r"""
## Export for the group comparison
""")
code(r"""
os.makedirs("results", exist_ok=True)
np.savez("results/scores_model3_CNN.npz", test_raw=test_raw, k_one=k_one, k_age=k_age, cv_scores=cv_scores,
         test_names=names_test, y_test=y_test, config=str(FINAL_CONFIG), margin_one=MARGIN_ONE, margin_age=MARGIN_AGE)
print("saved results/scores_model3_CNN.npz")
""")

md(r"""
# 9. Summary and discussion

- **Result:** with the per-age threshold the CNN flags all 5 abnormal packs and no normal pack, first alarm at about
  cycle 11, and always points to the right cell.
- **Main message:** the architecture changes made little difference; the gain comes from a threshold that follows the
  healthy aging.
- **What the CNN adds** over Model 0/1: an absolute reference, how low a healthy cell may be at this current, charge
  and age. Normal test packs score a bit higher than the training packs (small domain shift between packs, L10).
- **Limitations:** only 10 healthy packs for the threshold; the hyperparameters were chosen with healthy data only
  (no check that a design does not "explain away" a faulty cell); the test score is a mean of 5 CNNs and therefore a
  bit smoother than the held-out scores.
- **Roadmap question:** compare the AMOC numbers with Model 1 ("gap per ampere, per age").
""")
