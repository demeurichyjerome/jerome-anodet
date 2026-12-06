# Step 6: final evaluation on the test packs (5 folds), export of the scores, conclusion

md(r"""
# 7. Final evaluation on the test packs

Only now do we look at the test packs, with the configuration and smoothing $S$ entered by hand in section 6. For every fold
the CNN trained on its 8 packs is applied unchanged to the 10 test packs; the threshold is the P99 of the smoothed
scores of its 2 **clean** validation packs. We report mean ± std over the 5 folds:
- **AP** over all test pack-cycles (label = pack label), threshold-free.
- **Detected abnormal packs** (at least one alarm) and **false-alarm normal packs** (at least one alarm in a normal
  pack): the price of the detection.
- **First alarm** per abnormal pack, and **localization**: is the worst cell at the first alarm cell 1?
""")
code(r"""
final = []
for fold, r in enumerate(final_results):
    vhat = cnn_predict(r["model_out"], I_test, test_packs)[..., None]
    s_raw, worst = pack_scores(cell_scores(Y_test - vhat))
    s = moving_mean_backward(s_raw, CHOSEN_S)
    thr = np.percentile(moving_mean_backward(r["clean"], CHOSEN_S), HP["threshold_percentile"])
    alarms = [first_alarm(si, thr) for si in s]
    final.append({
        "score_raw": s_raw, "score": s, "threshold": thr, "alarms": alarms,
        "AP": average_precision_score(np.repeat(y_test, n_cycles), s.ravel()),
        "detected": sum(a is not None for a, y in zip(alarms, y_test) if y == 1),
        "false_alarm_packs": sum(a is not None for a, y in zip(alarms, y_test) if y == 0),
        "localized": sum(worst[i, a] == 0 for i, a in enumerate(alarms) if y_test[i] == 1 and a is not None)})

for key in ["AP", "detected", "false_alarm_packs", "localized"]:
    m, sd = mean_std(final, key)
    print(f"{key:<18s} {m:6.2f} ± {sd:.2f}" + ("   (of 5)" if key != "AP" else ""))
print()
print("first alarm cycle per test pack and fold (None = no alarm):")
for i, name in enumerate(names_test):
    print(f"  {name:<18s}", [f["alarms"][i] for f in final])
""")

md(r"""
## Key plot: smoothed pack scores of all folds, and the first alarms

**Why this plot?** It shows the final answer to questions 1–3 in one figure and how much it depends on the fold
(i.e. on which 8 packs the CNN was trained and which 2 packs set the threshold).
- **(a)** Smoothed pack score of the 10 test packs for fold 0, with its threshold.
- **(b)** First alarm cycle of each test pack in each fold (one dot per fold; dots at "no alarm" mean the pack was
  never flagged). Ideal: red dots early, blue dots at "no alarm".
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
for i in range(len(test_packs)):
    ax.plot(final[0]["score"][i], color="tab:red" if y_test[i] else "tab:blue", lw=1)
ax.axhline(final[0]["threshold"], color="k", ls="--", lw=1, label="threshold fold 0")
ax.plot([], [], color="tab:red", label="abnormal"); ax.plot([], [], color="tab:blue", label="normal")
ax.set_xlabel("Cycle"); ax.set_ylabel(f"Pack score, smoothed over S = {CHOSEN_S} [mV]")
ax.set_title("(a) Test packs, fold 0"); ax.legend(fontsize=8)

ax = axes[1]
rng = np.random.default_rng(SEED)
for i, name in enumerate(names_test):
    a = np.array([n_cycles + 5 if f["alarms"][i] is None else f["alarms"][i] for f in final])
    ax.scatter(a, i + rng.uniform(-0.15, 0.15, len(a)), color="tab:red" if y_test[i] else "tab:blue", s=25)
ax.axvline(n_cycles, color="grey", lw=0.8)
ax.set_yticks(range(len(names_test))); ax.set_yticklabels(names_test, fontsize=8)
ax.set_xticks([0, 20, 40, 60, 80, 100, 105]); ax.set_xticklabels(["0", "20", "40", "60", "80", "100", "no\nalarm"])
ax.set_xlabel("First alarm cycle"); ax.set_title("(b) First alarm per test pack, one dot per fold")
plt.tight_layout()
plt.show()
""")

md(r"""
## Export of the scores for the group

All methods of the group save the same arrays, so that one shared script can compare them with the same folds,
threshold rule, smoothing and metrics: the **unsmoothed** pack score per test pack and cycle for every fold
(shape folds × packs × 100), the clean validation scores per fold, the pack names and the chosen smoothing $S$.
""")
code(r"""
os.makedirs("results", exist_ok=True)
np.savez("results/scores_CNN.npz",
         test_scores=np.stack([f["score_raw"] for f in final]),        # (folds, test packs, cycles)
         val_scores=np.stack([r["clean"] for r in final_results]),       # (folds, 2, cycles)
         test_names=names_test, y_test=y_test, smoothing=CHOSEN_S, config=str(FINAL_CONFIG))
print("saved results/scores_CNN.npz")
# in Colab: download it with  from google.colab import files; files.download("results/scores_CNN.npz")
""")

md(r"""
# 8. Summary and discussion

**What we did.** A causal 1D-CNN learns from the current history (current, removed charge, cycle number) the voltage
of a healthy cell, trained only on normal packs. The anomaly score is the one-sided residual of each cell, the pack
score the worst cell, the threshold the P99 of healthy validation packs. All hyperparameters were chosen with 5-fold
CV and a physics-based synthetic fault, without the test packs.

**Questions to answer in the presentation (read them off the outputs above):**
1. *Can we tell abnormal from normal packs?* → AP and detected / false-alarm packs in section 7.
2. *How early?* → first alarm cycles in plot 7(b); compare with the exploration (the deviation becomes visible after
   about … cycles).
3. *Which cell?* → localization in section 7; the model never saw the cell index.

**Critical points**
- The threshold rests on only 2 healthy validation packs per fold; the false-alarm rate on new packs can be higher
  than 1 %.
- The synthetic fault models only extra resistance; its size (20 mΩ) was chosen with some knowledge of the data.
- Early-stop cycles (current drops to 0 A) are rare in training, so the prediction there is less reliable.
- The CNN predicts one "typical cell"; if *several* cells of a pack aged faster, the reference would shift. The pack
  median of the residuals would be a more robust reference (possible improvement).
- Results vary between folds (see ± std): with 10 training packs, every conclusion is uncertain.
""")
