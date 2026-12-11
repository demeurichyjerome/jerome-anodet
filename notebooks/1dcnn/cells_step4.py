# Step 4: from residual to anomaly score, threshold, first look at detection

md(r"""
# 5. From the residual to an anomaly score

The CNN gives the voltage of a typical healthy cell. For every cell $c$ we have the residual
$r_c(t) = V_c(t) - \hat V(t)$. We turn it into one number per cell and cycle, and one number per pack and cycle:

- **One-sided:** a cell with too high resistance is *below* the prediction. A cell above the prediction is not
  suspicious for our question, so we keep only $\max(0, -r_c(t))$.
- **Cell score** = mean of $\max(0, -r_c(t))$ over the 79 time steps of the cycle, in mV (as the per-cycle averaging
  of the N-CMAPSS notebooks 07a/07b).
- **Pack score** = the worst cell of the pack (maximum over the 10 cells). The index of that cell is our answer to
  question 3 (which cell?). Because every cell gets the same treatment, the score does not depend on the cell
  position.
- **Cycles that stop early** get score 0 (no alarm), as in Model 1: the current drops to 0 A, the prediction there
  is not meaningful.
- **Threshold (first look)** = the highest pack score of the 2 **healthy validation packs** of this fold. The final
  threshold (section 7) uses the held-out scores of all 10 training packs. The test packs are not used.
- **First alarm** = the first cycle in which the pack score is above the threshold.
""")
code(r"""
def cell_scores(R):
    # R: residual (packs, cycles, steps, cells) in mV -> one-sided mean per cell and cycle, (packs, cycles, cells)
    return np.maximum(0.0, -R).mean(axis=2)


def pack_scores(cs, cut):
    # cs: (packs, cycles, cells), cut: early-stop cycles (packs, cycles)
    # -> pack score (packs, cycles) = worst cell, 0 in early-stop cycles; and the index of the worst cell
    score = cs.max(axis=2)
    score[cut] = 0
    return score, cs.argmax(axis=2)


def first_alarm(score, threshold):
    # first cycle with score above the threshold, None if there is no alarm
    above = np.where(score > threshold)[0]
    return int(above[0]) if len(above) else None


score_val, worst_val = pack_scores(cell_scores(R_val), early_stop_mask(I_trv, val_packs))
score_test, worst_test = pack_scores(cell_scores(R_test), early_stop_mask(I_test, test_packs))
threshold = score_val.max()
print(f"threshold (highest score of the 2 healthy validation packs): {threshold:.2f} mV")
print()
print(f"{'test pack':<18s} {'label':>5s} {'first alarm':>12s} {'cycles above':>13s} {'most frequent worst cell':>25s}")
for i, name in enumerate(names_test):
    fa = first_alarm(score_test[i], threshold)
    above = score_test[i] > threshold
    cell = np.bincount(worst_test[i][above], minlength=n_cells).argmax() if above.any() else "-"
    print(f"{name:<18s} {y_test[i]:>5d} {str(fa):>12s} {above.sum():>13d} {str(cell):>25s}")
""")

md(r"""
## Key plot: pack score over the 100 cycles

**Why this plot?** This is the plot that answers questions 1 and 2. For every pack we draw the pack score per cycle:
healthy validation packs (grey), normal test packs (blue), abnormal test packs (red), and the threshold (black dashed).
A good detector keeps the grey and blue curves below the threshold and lifts the red curves above it, as early as
possible. Cycles with an early stop have score 0 (no alarm).
""")
code(r"""
def plot_pack_scores(ax, score_val, score_test, threshold, title):
    cyc = np.arange(n_cycles)
    for s in score_val:
        ax.plot(cyc, s, color="grey", lw=0.8, alpha=0.7)
    for i, s in enumerate(score_test):
        ax.plot(cyc, s, color="tab:red" if y_test[i] else "tab:blue", lw=1, alpha=0.8)
    ax.axhline(threshold, color="k", ls="--", lw=1)
    ax.plot([], [], color="grey", label="validation packs (healthy)")
    ax.plot([], [], color="tab:blue", label="test, normal")
    ax.plot([], [], color="tab:red", label="test, abnormal")
    ax.plot([], [], "k--", label="threshold (max of validation packs)")
    ax.set_xlabel("Cycle"); ax.set_ylabel("Pack score [mV]")
    ax.set_title(title); ax.legend(fontsize=8)


fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
plot_pack_scores(axes[0], score_val, score_test, threshold, "(a) Pack score per cycle")
plot_pack_scores(axes[1], score_val, score_test, threshold, "(b) Same, log scale")
axes[1].set_yscale("symlog", linthresh=1)
plt.tight_layout(); save(fig, "step5_pack_scores_fold0"); plt.show()
""")
md(r"""
## Think
- From which cycle on are the red curves clearly above the blue and grey ones? Is that earlier or later than in the
  raw voltage plot of step 1?
- Do normal test packs cross the threshold? In which cycles?
- Compare the grey (healthy validation) and blue (normal test) curves: are they on the same level? If not, the
  normal test packs are not exactly like the training packs (a small domain shift, L10). What does this mean for a
  threshold that is set on the validation packs?
- The threshold comes from only 2 validation packs (200 cycles). How stable is the maximum of 200 values?
- The healthy scores grow with the cycle number. What does one threshold for all cycles mean for young cycles?
- Is the localization right (cell 0 in the abnormal packs)? Remember the model never knew the cell index.
""")
