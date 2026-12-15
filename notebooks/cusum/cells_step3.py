# Step 3: alarm limit h from healthy held-out packs, choice of k (and B), final setting

md(r"""
# 5. The alarm limit h from healthy packs only

Every training pack gets an honest healthy CUSUM from the fold where it was held out: σ(n) comes from the other 8
packs, the pack itself never contributes. This gives 10 held-out healthy pack scores. The alarm limit is

**h = highest held-out healthy pack score** (over all packs and cycles), no margin, the same rule as "one k" in
Model 3. A per-age limit is not needed: the age is already handled by σ(n), and S is a sum, not one cycle.
""")
code(r"""
def heldout_scores(k, B=None, fault=None):
    # 5-fold CV. Returns the held-out healthy pack scores (10, cycles) and, if fault is given,
    # the scores of the same held-out packs with a synthetic fault (section 6)
    B = HP["baseline"] if B is None else B
    clean = np.zeros((n_packs, n_cycles))
    faulty = np.zeros((n_packs, n_cycles))
    for f, (tr, va) in enumerate(folds):
        d = change_since_start(x_trv, B)
        sig = sigma_per_age(d, cut_trv, tr)
        clean[va] = pack_score(cusum(standardize(d[va], sig), k, cut_trv[va], start=B))[0]
        if fault is not None:
            d_f = change_since_start(cell_feature(I_trv[va], fault(f, va)), B)
            faulty[va] = pack_score(cusum(standardize(d_f, sig), k, cut_trv[va], start=B))[0]
    return (clean, faulty) if fault is not None else clean


def first_alarm_cycle(score, h):
    # score: (packs, cycles) -> first cycle (1-based) with score > h, n_cycles + 1 if never
    above = score > h
    return np.where(above.any(axis=1), above.argmax(axis=1) + 1, n_cycles + 1)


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
# 6. Choosing the tolerance k

**Problem.** k decides which shift CUSUM looks for, but we have no faulty training data to measure how early an
anomaly is found, and the test packs must stay untouched.

**Solution (L12, physics-informed augmentation, as in Model 3 v15).** In every held-out pack one random cell gets an
extra, slowly growing resistance (0 → 20 mΩ over the 100 cycles): its voltage drops by ΔR(n) · I. This mimics a
faster-aging cell. h always comes from the **clean** held-out packs (section 5); the synthetic fault is used only to
compare the candidates.

**Metrics** (5-fold CV, one change at a time, as in NB 09b):
- **first alarm** of the 10 faulty held-out packs (mean ± std; lower = better);
- **estimated false alarms** on a new healthy pack (leave one pack out, % of cycles; lower = better).
""")
code(r"""
# ===== SET HERE: size of the synthetic fault =====
HP["delta_r_max"] = 0.020    # extra resistance of the faulty cell in the last cycle, in Ohm (20 mOhm)
""")
code(r"""
def inject_fault(fold, packs):
    # copy of V_trv[packs] where one random cell per pack gets a growing extra resistance
    Vf = V_trv[packs].copy()
    I_prev = np.concatenate([np.zeros_like(I_trv[packs][:, :, :1]), I_trv[packs][:, :, :-1]], axis=2)   # I(t-1)
    delta_r = HP["delta_r_max"] * np.arange(n_cycles) / (n_cycles - 1)                                 # per cycle
    fault_cells = np.random.default_rng(SEED + fold).integers(0, n_cells, size=len(packs))
    for i, cell in enumerate(fault_cells):
        Vf[i, :, :, cell] -= delta_r[:, None] * I_prev[i]
    return Vf


def run_candidates(configs):
    # configs: {label: (k, B)} -> per candidate: h, first alarms of the faulty packs, estimated false alarms
    out = {}
    for label, (k, B) in configs.items():
        clean, faulty = heldout_scores(k, B, fault=inject_fault)
        h = clean.max()
        out[label] = {"k": k, "B": B, "h": h, "first": first_alarm_cycle(faulty, h), "fa": loo_false_alarms(clean),
                      "clean": clean}
    return out


def plot_experiment(res, title):
    labels = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    first = np.array([res[l]["first"].mean() for l in labels]); sd = np.array([res[l]["first"].std() for l in labels])
    axes[0].errorbar(range(len(labels)), first, yerr=sd, fmt="o", color=TEAL, capsize=5)
    axes[0].set_ylabel("first alarm, synthetic fault [cycle]")
    axes[1].plot(range(len(labels)), [res[l]["fa"] for l in labels], "o", color=ORANGE, ms=8)
    axes[1].set_ylabel("est. false alarms, new healthy pack [%]")
    for ax in axes:
        ax.set_xticks(range(len(labels)), labels); ax.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout(); plt.show()
    table = pd.DataFrame({"h": [res[l]["h"] for l in labels], "first alarm mean": first, "first alarm std": sd,
                          "never alarmed": [(res[l]["first"] > n_cycles).sum() for l in labels],
                          "est. false alarms [%]": [res[l]["fa"] for l in labels]}, index=labels)
    display(table.round(1))
    return fig
""")
md("## 6.1 Experiment 1: tolerance k")
code(r"""
CANDIDATES = [0.5, 1.0, 2.0, 2.5, 3.0, 4.0]          # <- SET HERE: tolerances k to compare
exp_k = run_candidates({f"k = {k}": (k, HP["baseline"]) for k in CANDIDATES})
save(plot_experiment(exp_k, "Experiment 1: tolerance k (5-fold CV, synthetic fault 20 mΩ)"), "step6_exp_k")
""")
md(r"""**What we see:** with k ≤ 1 the healthy drifting cells build up S of 110 to 155, so h is high and the synthetic fault
is found only around cycle 70 to 74. From k = 2 on h falls fast: k = 2.5 gives h = 2.1, the earliest synthetic alarm
(41.9 ± 31.1) and 0.1 % estimated false alarms; k = 3 and 4 are about the same (44.4 and 48.5). The large spread comes
from the random fault cell: 2 of the 10 faulty packs are never alarmed with any k, because there the 20 mΩ fault is
smaller than the healthy drift of that cell. We take **k = 2.5**. Meaning: S only grows when a cell lies more than
2.5 healthy σ below its start, so on our data CUSUM works close to a threshold with a short memory.""")
code(r"""
# ===== ENTER BY HAND: best tolerance k from the plot above =====
CHOSEN_K = 2.5
""")
md(r"""
## 6.2 Experiment 2: baseline length B

A short baseline is noisy (the start level of a cell is estimated from few cycles); a long baseline starts the
watch later and may already contain the beginning of the drift.
""")
code(r"""
CANDIDATES = [5, 10, 20]                          # <- SET HERE: baseline lengths to compare
exp_b = run_candidates({f"B = {B}": (CHOSEN_K, B) for B in CANDIDATES})
save(plot_experiment(exp_b, f"Experiment 2: baseline length B (k = {CHOSEN_K})"), "step6_exp_b")
""")
md(r"""**What we see:** the three baselines are close: B = 5 gives 45.3 ± 29.2, B = 10 41.9 ± 31.1 and B = 20 40.9 ± 23.7,
with 0.2, 0.1 and 0.5 % estimated false alarms. The error bars overlap. B = 20 is a little earlier on the synthetic
fault but watches a cell only from cycle 21 on and has more false alarms. We keep **B = 10**.""")
code(r"""
# ===== ENTER BY HAND: best baseline length B from the plot above =====
CHOSEN_B = 10
HP["k"], HP["baseline"] = CHOSEN_K, CHOSEN_B
""")
md(r"""
**Limitation:** the synthetic fault (20 mΩ, linear) only adds resistance and is a guess of the real anomaly. It is
used only to compare k and B; the alarm limit itself comes from clean healthy packs.

# 7. Final setting, frozen before testing

- σ(n) from all 10 training packs; the baseline of every test cell from its own first B cycles;
- h = highest held-out healthy pack score with the chosen k and B (section 5), no margin;
- an alarm is "score / h > 1", the same normalization as in Model 0, 1 and 3.

**Overlap of the validation data:** the same held-out packs were used to choose k and B (with the synthetic fault)
and to set h. A clean separation would need nested cross validation; the untouched test packs in section 8 check
whether the setting holds.
""")
code(r"""
final = run_candidates({"final": (HP["k"], HP["baseline"])})["final"]
cv_scores, H = final["clean"], final["h"]
sigma_all = sigma_per_age(change_since_start(x_trv), cut_trv, np.arange(n_packs))
print(f"final: k = {HP['k']}, B = {HP['baseline']}, h = {H:.1f}")
print(f"estimated false alarms on a new healthy pack: {final['fa']:.1f} % of cycles")
print(f"synthetic fault: first alarm {final['first'].mean():.1f} ± {final['first'].std():.1f}")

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
