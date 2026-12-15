# Step 3: alarm limit h from healthy held-out packs, choice of k (and B), final setting

md(r"""
# 5. The alarm limit h from healthy packs only

Every training pack gets an honest healthy CUSUM from the fold where it was held out: σ(n) comes from the other 8
packs, the pack itself never contributes. This gives 10 held-out healthy pack scores. The alarm limit is

**h = highest held-out healthy pack score** (over all packs and cycles), no margin yet (7.1 adds one), the same rule as "one k" in
Model 3. A per-age limit is not needed: the age is already handled by σ(n), and S is a sum, not one cycle.
""")
code(r"""
def heldout_scores(k, B=None):
    # 5-fold CV. Returns the held-out healthy pack scores (10, cycles); sigma(n) of each fold from its 8 training packs
    B = HP["baseline"] if B is None else B
    clean = np.zeros((n_packs, n_cycles))
    for f, (tr, va) in enumerate(folds):
        d = change_since_start(x_trv, B)
        sig = sigma_per_age(d, cut_trv, tr)
        clean[va] = pack_score(cusum(standardize(d[va], sig), k, cut_trv[va], start=B))[0]
    return clean


def loo_false_alarms(clean):
    # leave one pack out: h from 9 held-out packs, % of alarm cycles in the 10th; mean over the 10 packs
    return 100 * np.mean([(clean[p] > np.delete(clean, p, axis=0).max()).mean() for p in range(n_packs)])


cv_clean = heldout_scores(HP["k"])
h_start = cv_clean.max()
print(f"k = {HP['k']}: h = {h_start:.1f} (set by {names_trv[cv_clean.max(axis=1).argmax()]})")
print(f"estimated false alarms on a new healthy pack: {loo_false_alarms(cv_clean):.1f} % of cycles")
""")
md("## Key plot: held-out healthy pack scores and the alarm limit h")
code(r"""
fig, ax = plt.subplots(figsize=(9, 4))
for p in range(n_packs):
    ax.plot(cycles, cv_clean[p], color=GREY, lw=0.8, alpha=0.8)
ax.axhline(h_start, color=TEAL, lw=2, label=f"h = {h_start:.1f}")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score = largest S"); ax.set_title(f"k = {HP['k']}", loc="left")
ax.legend()
plt.tight_layout(); save(fig, "step5_h_start"); plt.show()
print("largest S per held-out pack:", np.round(cv_clean.max(axis=1), 1))
""")
md(r"""
**What we see:** with k = 0.5, 9 of the 10 held-out healthy packs build up a large S (largest S between 22 and 155);
only pack 09 stays near 0. Pack 02 sets h = 154.5. Because S is a sum, one healthy cell with a long, slow drift is
enough to push h up, and a high h delays every alarm. The estimated false-alarm rate (0.9 % of cycles) is low only
because h is so high. Section 6 checks whether a larger tolerance k helps.
""")
md(r"""
# 6. Choosing the tolerance k with healthy data only

**Problem.** k decides which shift CUSUM looks for, but all training packs are healthy and the test packs must stay
untouched, so we cannot measure how early a real anomaly is found. We also do not want to build artificial faults
into our packs.

**Idea: expected delay from the CUSUM formula.** If a cell lies lastingly δ healthy σ below its start, S grows by
δ − k per cycle. With the alarm limit h from the healthy packs (section 5), the alarm comes after about

delay ≈ h / (δ − k) + 1 cycles (only if δ > k; for δ ≤ k S does not grow and the shift is never found).

δ is a **design choice**, set by hand once: the smallest lasting shift we want to find. We take δ = 3, a cell 3
healthy σ below its start is clearly outside the healthy range (in the healthy packs z is mostly between −2 and 2,
plot 4(a)). h depends on k and comes from the 5-fold CV on healthy packs only, so everything here uses healthy data.

**Metrics** (one change at a time, as in NB 09b):
- **expected delay** for the shift δ (lower = better);
- **estimated false alarms** on a new healthy pack (leave one pack out, % of cycles; lower = better).

The baseline length B stays at 10 (section 3): without faulty data there is no criterion that would rank it.
""")
code(r"""
# ===== SET HERE: smallest lasting shift we want to find, in healthy sigma =====
HP["delta"] = 3.0
""")
code(r"""
def expected_delay(h, k, delta):
    # cycles until S > h for a lasting shift delta (in healthy sigma); inf if delta <= k (never found)
    return np.floor(h / (delta - k)) + 1 if delta > k else np.inf


def run_candidates(ks, B=None):
    # ks: tolerances -> per k: h from the held-out healthy packs, estimated false alarms, held-out scores
    out = {}
    for k in ks:
        clean = heldout_scores(k, B)
        out[k] = {"h": clean.max(), "fa": loo_false_alarms(clean), "clean": clean}
    return out


def plot_experiment(res, deltas, title):
    ks = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for delta, col, lw in zip(deltas, [GREY, TEAL, DARK], [1, 2.5, 1]):
        d = [expected_delay(res[k]["h"], k, delta) for k in ks]
        axes[0].plot(range(len(ks)), np.where(np.isinf(d), np.nan, d), "o-", color=col, lw=lw,
                     label=f"δ = {delta}" + (" (chosen)" if delta == HP["delta"] else ""))
        for x, v in enumerate(d):
            if np.isinf(v):
                axes[0].plot(x, 1, "x", color=col, ms=9)
    axes[0].set_yscale("log"); axes[0].set_ylabel("expected delay [cycles], x = never")
    axes[0].legend(fontsize=9)
    axes[1].plot(range(len(ks)), [res[k]["fa"] for k in ks], "o", color=ORANGE, ms=8)
    axes[1].set_ylabel("est. false alarms, new healthy pack [%]")
    for ax in axes:
        ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks]); ax.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout(); plt.show()
    table = pd.DataFrame({"h": [res[k]["h"] for k in ks],
                          **{f"delay δ = {dl}": [expected_delay(res[k]["h"], k, dl) for k in ks] for dl in deltas},
                          "est. false alarms [%]": [res[k]["fa"] for k in ks]}, index=[f"k = {k}" for k in ks])
    display(table.round(1))
    return fig
""")
md("## 6.1 Experiment: tolerance k")
code(r"""
CANDIDATES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]          # <- SET HERE: tolerances k to compare
exp_k = run_candidates(CANDIDATES)
save(plot_experiment(exp_k, [2.0, HP["delta"], 4.0],
                     f"Tolerance k: expected delay from h (healthy CV), δ = {HP['delta']} chosen"), "step6_exp_k")
""")
md(r"""**What we see:** h falls steeply with k: 154.5 at k = 0.5, 66.5 at k = 1.5, 23.9 at k = 2 and only 2.1 at
k = 2.5, because a larger tolerance stops the healthy drifting cells from adding up. For the chosen δ = 3 the expected
delay therefore drops from 62 cycles (k = 0.5) to 24 (k = 2) and 5 (k = 2.5); k = 3 can never find a shift of 3σ.
k = 2.5 also has the lowest estimated false alarms (0.1 %; k = 1.5 and 2 reach 2.1 and 3.7 %). We take **k = 2.5**.
The choice depends on δ: for δ = 2 only k ≤ 1.5 can find the shift and k = 0.5 is best (104 cycles); for δ = 4 k = 2.5
and 3 are equal (2 cycles). Meaning of k = 2.5: S only grows when a cell lies more than 2.5 healthy σ below its start,
so on our data CUSUM works close to a threshold with a short memory.""")
code(r"""
# ===== ENTER BY HAND: best tolerance k from the plot above =====
CHOSEN_K = 2.5
HP["k"] = CHOSEN_K
""")
md(r"""
**Limitation:** the expected delay assumes a constant shift of δ from the start of the watch; a real faster-aging cell
drifts slowly, so the real delay is longer. It is used only to rank k. The choice depends on δ, which we set by hand.

# 7. Final setting, frozen before testing

- σ(n) from all 10 training packs; the baseline of every test cell from its own first B cycles;
- h = highest held-out healthy pack score with the chosen k (section 5), times a margin from the nested CV (7.1);
- an alarm is "score / h > 1", the same normalization as in Model 0, 1 and 3.

**Overlap of the validation data:** the same held-out packs were used to choose k and to set h. A clean separation
would need nested cross validation; the untouched test packs in section 8 check whether the setting holds.
""")
code(r"""
final = exp_k[HP["k"]]
cv_scores, H = final["clean"], final["h"]
sigma_all = sigma_per_age(change_since_start(x_trv), cut_trv, np.arange(n_packs))
print(f"final: k = {HP['k']}, B = {HP['baseline']}, h = {H:.1f}")
print(f"estimated false alarms on a new healthy pack: {final['fa']:.1f} % of cycles")
print(f"expected delay for a shift of {HP['delta']} sigma: {expected_delay(H, HP['k'], HP['delta']):.0f} cycles")

fig, ax = plt.subplots(figsize=(9, 4))
for p in range(n_packs):
    ax.plot(cycles, cv_scores[p], color=GREY, lw=0.8, alpha=0.8)
ax.axhline(H, color=TEAL, lw=2, label=f"h = {H:.1f}")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score = largest S"); ax.legend()
ax.set_title(f"Final: k = {HP['k']}, B = {HP['baseline']}", loc="left")
plt.tight_layout(); save(fig, "step7_final_h"); plt.show()
""")
md(r"""**What we see:** with k = 2.5 the held-out healthy pack scores are 0 in most cycles and show short peaks only; they
die out again because the reset max(0, …) works. The highest peak (2.1, around cycle 83) sets h. Estimated false
alarms on a new healthy pack: 0.1 % of cycles.""")
md(r"""
## 7.1 Check with nested cross validation, and the margin

Above, the same held-out packs choose k and set h, so the estimated false-alarm rate can be too optimistic. CUSUM
needs no training, so a **nested CV** costs only seconds:

- **outer loop**, the 5 group folds (8 : 2): the 2 outer packs stay out completely and play "new healthy pack";
- **inner loop** on the 8 packs, 4 folds (6 : 2): σ(n) from 6 packs, CUSUM on the 2 held-out ones; with the 8
  honest scores we choose k (expected-delay rule, δ = 3) and h (highest score), exactly as in sections 5 and 6;
- back outside: σ(n) from all 8 packs, the inner k and h, applied to the 2 outer packs. We note **peak / h** (above 1 =
  false alarm) and the share of cycles above h.

The outer packs never influenced k or h, so their peak / h is honest data for a **margin**: the smallest factor on h
that would have kept all 10 outer packs below the limit.
""")
code(r"""
N_INNER = 4


def heldout_scores_on(packs, k, B=None):
    # CV inside the given packs only: returns honest healthy scores (len(packs), cycles)
    B = HP["baseline"] if B is None else B
    d = change_since_start(x_trv, B)
    out = np.zeros((len(packs), n_cycles))
    for tr, va in KFold(N_INNER, shuffle=True, random_state=SEED).split(packs):
        sig = sigma_per_age(d, cut_trv, packs[tr])
        out[va] = pack_score(cusum(standardize(d[packs[va]], sig), k, cut_trv[packs[va]], start=B))[0]
    return out


def choose_k(packs, ks, delta):
    # expected-delay rule of section 6 on the given packs; ties -> lower estimated false alarms
    h = {k: heldout_scores_on(packs, k).max() for k in ks}
    delay = {k: expected_delay(h[k], k, delta) for k in ks}
    best = min(ks, key=lambda k: delay[k])
    return best, h[best]


rows, outer_scores = [], np.zeros((n_packs, n_cycles))
for f, (tr, va) in enumerate(folds):
    k_f, h_f = choose_k(tr, CANDIDATES, HP["delta"])
    d = change_since_start(x_trv)
    sig = sigma_per_age(d, cut_trv, tr)
    sc = pack_score(cusum(standardize(d[va], sig), k_f, cut_trv[va]))[0]
    outer_scores[va] = sc / h_f if h_f > 0 else np.where(sc > 0, np.inf, 0)
    for i, p in enumerate(va):
        rows.append({"outer fold": f, "outer pack": str(names_trv[p]), "inner k": k_f, "inner h": round(h_f, 2),
                     "peak / h": round(outer_scores[p].max(), 2),
                     "cycles above h [%]": (outer_scores[p] > 1).mean() * 100})
nested = pd.DataFrame(rows)
display(nested)
ratios = outer_scores.max(axis=1)
print(f"nested estimate of false alarms on a new healthy pack: {(outer_scores > 1).mean() * 100:.1f} % of cycles,"
      f" {(ratios > 1).sum()} of {n_packs} packs with at least one alarm")
print(f"margin that keeps all outer packs below h: {max(1.0, ratios.max()):.2f}")
""")
md("## Key plot: outer healthy packs relative to their inner h")
code(r"""
fig, ax = plt.subplots(figsize=(10, 3.8))
order = np.argsort(ratios)
ax.bar(range(n_packs), ratios[order], color=[ORANGE if r > 1 else TEAL for r in ratios[order]])
ax.axhline(1, color=DARK, ls="--", label="h (no margin)")
ax.set_xticks(range(n_packs), [str(names_trv[p]).replace("train_val_", "") for p in order], rotation=30)
ax.set_ylabel("peak / inner h"); ax.legend()
ax.set_title("Nested CV: highest score of every outer healthy pack, relative to h", loc="left")
plt.tight_layout(); save(fig, "step7_nested"); plt.show()
""")
md(r"""**What we see:** the inner loop picks k = 2.5 in all 5 outer folds, so the choice of k is stable. h is not:
it ranges from 1.7 to 17.4, because it is set by the single highest healthy peak in only 8 packs. 9 of the 10 outer
packs stay below their h (peak / h from 0 to 0.51); only pack 05 crosses it in 1 cycle (peak 1.16 × h). Nested estimate:
0.1 % of cycles on a new healthy pack, the same as the simple estimate in section 7. A margin of **1.16** would have
kept all 10 outer packs below the limit. It comes only from training packs that never influenced k or h, so we use it.
With 10 packs it is still a rough value.""")
code(r"""
# ===== ENTER BY HAND: margin on h from the nested CV above (1.0 = no margin) =====
MARGIN = 1.16
H_FINAL = MARGIN * H
print(f"final alarm limit: h × margin = {H:.2f} × {MARGIN} = {H_FINAL:.2f}")
""")
