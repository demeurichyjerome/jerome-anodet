# Step 4: from residual to anomaly score, threshold, first look at detection

md(r"""
# 5. From the residual to an anomaly score

We turn the residuals into one number per pack and cycle:
- **cell score** = mean over the cycle of how far the cell lies **below** the prediction, in mV (one-sided, as in
  NB 09a; per-cycle averaging as in NB 07a);
- **pack score** = the worst of the 10 cells; its index answers question 3 (which cell);
- **early-stop cycles** get score 0 (no alarm), as in Model 1.

Here we only look at the 2 healthy validation packs of fold 0. The test packs stay untouched until section 8.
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
print("pack score of the 2 healthy validation packs [mV]:")
for i, p in enumerate(val_packs):
    print(f"  {names_trv[p]}: median {np.median(score_val[i]):5.2f}, cycles 1-50 max {score_val[i, :50].max():5.2f}, "
          f"cycles 51-100 max {score_val[i, 50:].max():5.2f}")
""")

md(r"""
## Key plot: pack score of healthy packs over the 100 cycles

Pack score per cycle of the 2 validation packs (not seen in training), linear and log axis.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, title in [(axes[0], "(a) Pack score per cycle"), (axes[1], "(b) Same, log scale")]:
    for i, p in enumerate(val_packs):
        ax.plot(np.arange(1, n_cycles + 1), score_val[i], lw=1, label=names_trv[p])
    ax.set_xlabel("Cycle"); ax.set_ylabel("Pack score [mV]"); ax.set_title(title); ax.legend(fontsize=8)
axes[1].set_yscale("symlog", linthresh=1)
plt.tight_layout(); save(fig, "step5_pack_scores_val"); plt.show()
""")
md(r"""
**What we see**
- Up to cycle 50 the healthy score stays low (below 14 mV); after cycle 70 it becomes noisy with single peaks up to
  about 38 mV.
- The two packs lie on different levels (pack 02 around 5–15 mV, pack 09 mostly below 5 mV): healthy packs differ, so
  two packs are too few for a threshold. Section 7 uses all 10 training packs.
- A single threshold for all cycles would be set by the old, noisy cycles and be far too high for young cycles. This
  motivates the **per-age threshold** of section 7.
- The zeros are early-stop cycles.
""")
