# Step 4: test with the evaluation of Model 0/1/3, localization and onset, summary

md(r"""
# 8. Test: evaluation as in Model 0, 1 and 3

Only now are the test packs used, once, with the frozen setting. The evaluation functions are copied unchanged from
the Model 0/1 notebooks: confusion matrix per pack, first alarm, AMOC.

We evaluate two variants to see what the nested CV brings:
1. **with nested CV**: limit h × margin 1.16 (our final setting, section 7.1);
2. **without nested CV**: limit h from the simple CV only (sections 5 to 7), no margin.

k, B, σ(n) and the CUSUM scores are the same; only the alarm limit differs.
""")
code(r"""
# ---- test packs: used once from here on ----
S_test = cusum(standardize(d_test, sigma_all), HP["k"], cut_test)
test_raw, worst_cell = pack_score(S_test)
test_scores = {"with nested CV (h × 1.16)": test_raw / H_FINAL,     # normalized: alarm if > 1
               "without nested CV (h)": test_raw / H}
VARIANT_COLOURS = [TEAL, ORANGE]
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
## Key plot: test scores against both limits, and AMOC curve

(a) The 10 test packs against the two frozen limits (log scale). (b) AMOC: for every possible limit, false alarms on
normal test cycles (x) vs. mean first alarm of the abnormal packs (y). Both variants have the same scores, so they
share one curve and differ only in their operating point (dot).
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ax = axes[0]
for i in range(len(names_test)):
    ax.plot(cycles, test_raw[i], color=ORANGE if y_test[i] else GREY, lw=1, alpha=0.8)
ax.axhline(H_FINAL, color=TEAL, lw=2, label=f"with nested CV: h × 1.16 = {H_FINAL:.2f}")
ax.axhline(H, color=TEAL, lw=1.5, ls="--", label=f"without nested CV: h = {H:.2f}")
ax.plot([], [], color=ORANGE, label="abnormal test packs"); ax.plot([], [], color=GREY, label="normal test packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score = largest S"); ax.set_title("(a) Test packs", loc="left")
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(bottom=0); ax.legend(fontsize=8)
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=VARIANT_COLOURS, ax=axes[1])
axes[1].set_title("(b) AMOC", loc="left")
plt.tight_layout(); save(fig, "step8_test_amoc"); plt.show()
""")
md(r"""**What we see**
- **With nested CV** (h × 1.16 = 2.38): 5 TP, 0 FP; first alarms at cycles 15, 14, 15, 16 and 14 (mean 14.8).
- **Without nested CV** (h = 2.05): 5 TP, 2 FP; first alarms at cycles 14, 14, 15, 15 and 14 (mean 14.4); the two
  normal packs test_normal_05 (cycle 38) and test_normal_04 (cycle 75) cross h once, 0.4 % of normal test cycles.
- The margin removes both false alarms and costs 0.4 cycles of earliness. It holds only just: the two normal peaks
  reach 0.94 and 0.98 of the higher limit.
- After the alarm the abnormal packs keep growing to S = 40 to 130, 17 to 55 times the limit: the drift lasts and
  CUSUM adds it up.
- (b) The AMOC is almost flat: at 0 % false alarms the mean first alarm is 14.8, at ≤ 1 % 13.4. The abnormal packs
  rise so steeply after cycle 12 that the exact limit hardly changes the first alarm; what the limit decides is the
  false alarms.""")

md(r"""
## Which cell, and when did the change start?

CUSUM gives two extra answers. **Which cell:** the cell with the largest S at the first alarm. **Start of the change:**
the last cycle before the alarm in which S of that cell was still 0, plus one (theory notes, hand example).

## Key plot: S of all cells in the five abnormal test packs
""")
code(r"""
abn = np.where(y_test == 1)[0]
fig, axes = plt.subplots(1, len(abn), figsize=(17, 3.4), sharey=True)
rows = []
for ax, i in zip(axes, abn):
    fa = first_alarms(test_scores["with nested CV (h × 1.16)"][[i]], 1)[0]
    cell = worst_cell[i, fa - 1] if fa <= n_cycles else None
    for c in range(n_cells):
        ax.plot(cycles, S_test[i, :, c], color=ORANGE if c == cell else GREY, lw=1.5 if c == cell else 0.7)
    ax.axhline(H_FINAL, color=TEAL, lw=1.5)
    onset = None
    if cell is not None:
        zeros = np.where(S_test[i, :fa - 1, cell] == 0)[0]
        onset = int(zeros[-1]) + 2 if len(zeros) else 1
        ax.axvline(fa, color="k", ls=":", lw=1); ax.axvline(onset, color=ORANGE, ls=":", lw=1)
    ax.set_title(str(names_test[i]), fontsize=9); ax.set_xlabel("cycle")
    rows.append({"pack": names_test[i], "first alarm": fa, "alarm cell (0-based)": cell, "estimated start": onset})
axes[0].set_ylabel("S per cell"); axes[0].set_yscale("symlog", linthresh=1); axes[0].set_ylim(bottom=0)
plt.tight_layout(); save(fig, "step8_localization"); plt.show()
pd.DataFrame(rows)
""")
md(r"""**What we see:** in all 5 abnormal packs the alarm cell is cell 0, the right one. Before the alarm only this cell
builds up S; in test_abnormal_02 a second cell rises later but stays well below cell 0. The estimated start of the
change is cycle 11 to 13, one to three cycles after the end of the baseline: the drift is there as soon as CUSUM starts
watching, so the real start may be even earlier (the baseline of cycles 1–10 cannot see it).""")
md("## Summary figure for the slides: ROC/PRC vs. AMOC")
code(r"""
from sklearn.metrics import roc_auc_score

rows = []
for name, s in test_scores.items():
    rows.append({"variant": name,
                 "AUROC per pack": roc_auc_score(y_test, s.max(axis=1)),
                 "AUROC per cycle": roc_auc_score(np.repeat(y_test, n_cycles), s.ravel()),
                 "first alarm at h": first_alarms(s[y_test == 1], 1).mean(),
                 "first alarm, <= 1 % false alarms": first_alarm_at(amoc_curve(s, y_test), 1)})
summary = pd.DataFrame(rows).set_index("variant").round(2)
display(summary)

fig, (ax_t, ax) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
ax_t.axis("off")
ax_t.set_title("Model 4: CUSUM with and without nested CV", loc="left", color=ORANGE, fontsize=14, fontweight="bold")
table = ax_t.table(cellText=summary.reset_index().values,
                   colLabels=["variant", "AUROC\nper pack", "AUROC\nper cycle", "first alarm\nat h", "first alarm\n≤ 1 % FA"],
                   loc="center", cellLoc="center")
table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2.2)
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=VARIANT_COLOURS, ax=ax)
ax.plot([], [], "o", color=DARK, label="operating point (h from cross-validation)")
ax.legend(fontsize=10)
ax.set_title("AMOC: earliness vs false alarms (Model 4: CUSUM)", fontweight="bold")
plt.tight_layout(); save(fig, "step8_summary_amoc"); plt.show()
""")
md(r"""**What we see:** both variants have the same scores, so the same AUROC (1.0 per pack, 0.94 per cycle, the same level as Model 3); they differ only in the operating point (first alarm 14.8 vs. 14.4, 0 vs. 2 false-alarm packs). As
for the other models the ROC values cannot show the difference that matters: how early, at which false-alarm rate.""")
md("## Export for the group comparison")
code(r"""
os.makedirs("results", exist_ok=True)
np.savez("results/scores_model4_CUSUM.npz", test_raw=test_raw, h=H_FINAL, cv_scores=cv_scores, sigma=sigma_all,
         test_names=names_test, y_test=y_test, config=str({"k": HP["k"], "baseline": HP["baseline"]}))
print("saved results/scores_model4_CUSUM.npz")
""")
md(r"""# 9. Summary and discussion

- **Result:** with k = 2.5, B = 10, h from held-out healthy packs and a margin of 1.16 from the nested CV
  (no synthetic faults) CUSUM flags all 5 abnormal packs at cycle 14 to 16 (mean 14.8) and no normal pack, always
  points to cell 0 and gives the start of the change (cycle 11 to 13). Without the nested-CV margin the alarms come
  0.4 cycles earlier (mean 14.4) but 2 of 5 normal packs get one short false alarm each.
- **Main message:** CUSUM is built for a small, lasting shift. On our data healthy cells also drift slowly and
  steadily away from their start, so a small tolerance k adds up healthy drift and forces a very high h. The
  expected-delay rule (δ = 3, healthy data only) chose a large k = 2.5, which makes CUSUM close to a threshold with
  a short memory.
- **Assumptions that do not hold:** a constant healthy level (cells age) and independent values from cycle to cycle
  (a drifting cell stays low). Baseline per cell and σ per age repair part of this; the textbook ARL values do not
  apply, which is why h comes from the healthy packs.
- **What CUSUM adds** over Model 0/1/3: a simple, explainable rule with an estimated start of the change; no
  training except σ(n).
- **Limitations:** only 10 healthy packs for h; k chosen with
  the expected delay for a constant shift δ = 3 set by hand (a real cell drifts slowly, and another δ gives another
  k); B = 10 not tuned; h varies strongly over the folds (1.7 to 17.4 in the nested CV), and the margin from 10 packs is rough; the two highest normal test packs reach 0.94 and 0.98 of the limit; the baseline assumes
  that every cell is healthy in its first 10 cycles; only a shift of the mean is seen, not a change of the curve shape.
- **For the group comparison:** compare the AMOC numbers (first alarm 14.8, 0 false-alarm packs) with Model 1 and 3.""")
