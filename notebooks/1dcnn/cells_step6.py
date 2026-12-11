# Step 6: final threshold (one k vs per age, margin read from a plot), test evaluation with the group functions

md(r"""
# 7. Final threshold, frozen before testing

We use the same frame as Model 0 and Model 1:
- **Held-out scores of all 10 training packs.** Each of the 5 folds scores its 2 validation packs with a CNN that never
  saw them, so after 5 folds every training pack has an honest healthy score per cycle.
- **Two threshold variants** (as in Model 1):
  - *one k*: the highest held-out score of all cycles, times a margin;
  - *per age*: $k(n)$ = the highest held-out score in the sliding window of cycles $n-5 \dots n+4$, times a margin.
    Healthy scores grow with age, so young cycles get a lower threshold.
- **Margin** against the noise of a maximum of only a few values (Model 1 per age had 3 false-alarm packs without it).
- **Normalized score** = score / k, so an alarm is always "normalized score > 1" and the evaluation functions of
  Model 0/1 can be used unchanged.
- **Test score** = mean of the 5 fold CNNs (one score per pack and cycle, the same format as Model 0/1).
""")
code(r"""
HALF = 5                                               # sliding window: cycles n-5 ... n+4 (as in Model 1)


def window(n):
    return list(range(max(0, n - HALF), min(n_cycles, n + HALF)))


# held-out healthy scores of the 10 training packs, (10, cycles)
cv_scores = np.zeros((n_packs, n_cycles))
for r in final_results:
    cv_scores[r["val_packs"]] = r["clean"]


def thresholds(cv, per_age):
    # k per cycle (cycles,), before the margin
    if per_age:
        return np.array([cv[:, window(n)].max() for n in range(n_cycles)])
    return np.full(n_cycles, cv.max())
""")

md(r"""
## Choosing the margin: an honest false-alarm rate

How many false alarms would a new healthy pack get? We check it with the held-out scores (leave one pack out): the
threshold is computed from 9 packs and applied to the 10th, for every pack in turn and for several margins.

## Key plot: false alarms vs. margin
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
**Read the plot:** for each variant take the smallest margin at which its curve is clearly below 1 %. A larger margin
means fewer false alarms but later alarms. The two variants may get different margins (margin 1.0 = no margin).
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

**Why this plot?** It shows what the threshold is made of: the held-out scores of the 10 healthy training packs
(grey), the threshold "one k" and the threshold "per age". Where is the per-age threshold much lower than one k?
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
# 8. Test: evaluation as in Model 0 and Model 1

Only now are the test packs used, once. The functions below are copied unchanged from the Model 0/1 notebooks:
confusion matrix per pack (a pack is flagged if any cycle is above k), first alarm per abnormal pack, and the AMOC
curve (mean first-alarm cycle vs. % of normal test cycles above k).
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

- **(a)** The same plot as in section 7, now with the 10 test packs (score in mV). The thresholds are the ones frozen in
  section 7, unchanged. A pack gets its first alarm where its curve first crosses the line. This shows why one k alarms
  so late: the abnormal packs cross the per-age line early, but the one-k line only late or never.
- **(b)** AMOC: for every possible threshold, the share of normal test cycles above it (x) and the mean first alarm of
  the abnormal packs (y). Lower left is better. The dot is our operating point (k from the training packs).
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
## Summary figure for the slides: ROC/PRC vs. AMOC

Same layout as the Model 0 slide. Left: why ROC and PRC cannot rank our variants (per pack every variant is perfect;
per cycle the labels are wrong, because we do not know from which cycle a pack is abnormal). Right: the AMOC curve,
which measures what we care about: how early, at which false-alarm rate.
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
**Read it like the Model 0 slide:** per pack every variant gets AUROC = 1, so ROC cannot rank them. The AMOC curve
shows the difference: lower left is better; the dot is where we really operate (k from the training packs).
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

**Roadmap question of Model 3:** does modelling the load from the current (CNN) beat dividing by it (gap per ampere,
Model 1)? Compare the AMOC numbers above with Model 1 ("gap per ampere only, per age").

**What to say about the method**
- All 10 cells of a pack get the same input, so the CNN predicts the same voltage for all of them. Inside a pack the
  ranking of the cells is therefore the same as the ranking of the raw voltages. What the CNN adds over Model 0/1 is
  an **absolute** reference: how low a healthy cell may be at this current, charge and age. This also explains why
  normal test packs score higher than the training packs (small domain shift between packs, L10).
- The hyperparameters were chosen with a physics-based synthetic fault (L12); its size (20 mΩ) uses a little knowledge
  of the data, and it models only extra resistance, no capacity loss.
- The threshold rests on 10 healthy packs only; the margin was chosen with a leave-one-pack-out false-alarm estimate.
- The test score is the mean of 5 CNNs, the held-out scores come from single CNNs: the mean is a little smoother, so
  the real false-alarm rate on the test packs can be slightly lower than estimated.
""")
