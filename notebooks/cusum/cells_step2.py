# Step 2: baseline per cell, spread per age, the CUSUM itself

md(r"""
# 3. From the feature to the CUSUM input

## 3.1 Train / validation split by pack

The spread per age is estimated from healthy packs, and the alarm limit must be checked on healthy packs that were
**not** used for that estimate. We use the same folds as the group: `KFold(5, shuffle=True, random_state=42)` over
the 10 training packs, 8 packs to estimate, 2 to validate. Here we use fold 0; all 5 folds come in section 5.
""")
code(r"""
N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(kfold.split(np.arange(n_packs)))      # list of (train pack indices, validation pack indices)

train_packs, val_packs = folds[0]
print("training packs:  ", [str(names_trv[p]) for p in train_packs])
print("validation packs:", [str(names_trv[p]) for p in val_packs])
""")
md(r"""
## 3.2 Every cell against its own start (baseline)

From x we subtract the mean of the cell's first B cycles. The result **d = change since the start** in mV. CUSUM then
asks "has this cell become weaker than it was?", which is exactly "does it age faster?". Assumption: a cell is healthy
in its first B cycles. CUSUM watches a cell only from cycle B + 1 on.
""")
code(r"""
# ===== SET HERE: baseline =====
HP["baseline"] = 10    # B: number of first cycles that define the start level of every cell
""")
code(r"""
def change_since_start(x, B=None):
    # x: (packs, cycles, cells) -> d = x - mean of the first B cycles of the same cell, in mV
    B = HP["baseline"] if B is None else B
    return x - x[:, :B].mean(axis=1, keepdims=True)


d_trv = change_since_start(x_trv)
d_test = change_since_start(x_test)
cut_trv, cut_test = early_stop_mask(I_trv), early_stop_mask(I_test)
""")
md(r"""
## 3.3 Spread of the change per age

Healthy cells also drift apart with age. We estimate the spread **σ(n)** of d in cycle n from the healthy training
packs only, in a sliding window of 10 cycles around n (the same "per age" window as Model 1 and Model 3). Early-stop
cycles are left out. Dividing by σ(n) gives the standardized change z, in units of "healthy spread at this age".
""")
code(r"""
# ===== SET HERE: per-age window =====
HP["half"] = 5         # sliding window for sigma(n): cycles n-5 ... n+4 (as in Model 1 and 3)
""")
code(r"""
def sigma_per_age(d, cut, packs, half=None):
    # d: (packs, cycles, cells), cut: early-stop mask -> sigma(n) of the given healthy packs, (cycles,)
    half = HP["half"] if half is None else half
    B = HP["baseline"]
    sig = np.zeros(n_cycles)
    for n in range(n_cycles):
        win = np.arange(max(B, n - half), min(n_cycles, max(n, B) + half))     # only cycles after the baseline
        vals = d[packs][:, win][~cut[packs][:, win]]                            # (samples, cells)
        sig[n] = vals.std()
    return sig


def standardize(d, sig):
    # positive z = the cell lies below its own start (weaker), in units of the healthy spread at this age
    return -d / sig[None, :, None]


sigma_f0 = sigma_per_age(d_trv, cut_trv, train_packs)
for n in [10, 25, 50, 75, 99]:
    print(f"cycle {n + 1:3d}: sigma = {sigma_f0[n]:.1f} mV")
""")
md(r"""
## Key plot: change since the start and its spread per age (fold 0, training packs)

(a) d of all cells of the 8 training packs (grey) with the band ±2σ(n). (b) σ(n) compared with one fixed σ for all
cycles.
""")
code(r"""
fixed_sigma = d_trv[train_packs][:, HP["baseline"]:][~cut_trv[train_packs][:, HP["baseline"]:]].std()

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
ax = axes[0]
for p in train_packs:
    ax.plot(cycles, d_trv[p], color=GREY, lw=0.5, alpha=0.6)
ax.fill_between(cycles, -2 * sigma_f0, 2 * sigma_f0, color=TEAL_LIGHT, alpha=0.5, label="±2 σ(n)")
ax.axvline(HP["baseline"] + 0.5, color="k", ls=":", lw=1, label=f"end of baseline (cycle {HP['baseline']})")
ax.set_xlabel("cycle"); ax.set_ylabel("change since start d [mV]"); ax.legend(fontsize=8)
ax.set_title("(a) Healthy training cells, fold 0", loc="left")
ax = axes[1]
ax.plot(cycles, sigma_f0, color=TEAL, lw=2, label="σ(n), per age")
ax.axhline(fixed_sigma, color=DARK, ls="--", label=f"one fixed σ = {fixed_sigma:.1f} mV")
ax.set_xlabel("cycle"); ax.set_ylabel("σ [mV]"); ax.legend(fontsize=8)
ax.set_title("(b) Spread of the change", loc="left")
plt.tight_layout(); save(fig, "step3_baseline_sigma"); plt.show()
""")
md(r"""
**What we see**
- (a) After the baseline the healthy cells start at 0 and fan out slowly; the band follows this fan.
- (b) σ(n) grows from about 2 mV shortly after the baseline to about 13 mV at the end of life. One fixed σ would be
  too large for young cycles (a real drift would be seen too late) and too small for old cycles (healthy drift would
  give false alarms). We keep **σ per age**.
""")
md(r"""
# 4. The CUSUM

For every cell we keep a running sum S, starting at 0 after the baseline:

S(n) = max(0, S(n−1) + z(n) − k), alarm when S(n) > h.

- z(n) is the standardized change of cycle n (positive = weaker than at the start);
- **k (tolerance)** is subtracted every cycle: S only grows if z is larger than k on average. Rule of thumb: k = half of
  the shift we want to detect (shift 1σ → k = 0.5);
- max(0, …) resets S when the cell is normal again, so good cycles cannot be "saved up";
- **h (alarm limit)** is how much evidence we collect before the alarm.

**Early-stop cycles:** S keeps its value (no new evidence, no alarm), the same rule as "no alarm in early-stop
cycles" in Model 1 and 3.

**Pack score** = the largest S of its 10 cells; the cell with the largest S answers question 3. Note the names: in
the group frame the alarm limit is called k; here the limit is **h** and k is the tolerance.
""")
code(r"""
def cusum(z, k, cut, start=None):
    # z: (packs, cycles, cells), cut: early-stop mask (packs, cycles) -> S: (packs, cycles, cells)
    start = HP["baseline"] if start is None else start
    S = np.zeros_like(z)
    s = np.zeros((z.shape[0], z.shape[2]))
    for n in range(start, z.shape[1]):
        new = np.maximum(0.0, s + z[:, n] - k)
        s = np.where(cut[:, n][:, None], s, new)        # early-stop cycle: keep the old value
        S[:, n] = s
    return S


def pack_score(S):
    # S: (packs, cycles, cells) -> pack score (packs, cycles) = largest S, and the index of that cell
    return S.max(axis=2), S.argmax(axis=2)
""")
md(r"""
### Check with the hand example from our theory notes

z = 0.3, −0.8, 1.2, 0.9, 1.4, 0.2, 1.1, 1.6, 1.3 with k = 0.5 must give S = 0, 0, 0.7, 1.1, 2.0, 1.7, 2.3, 3.4, 4.2,
so with h = 4 the alarm comes in step 9.
""")
code(r"""
z_hand = np.array([0.3, -0.8, 1.2, 0.9, 1.4, 0.2, 1.1, 1.6, 1.3]).reshape(1, -1, 1)
S_hand = cusum(z_hand, k=0.5, cut=np.zeros((1, 9), bool), start=0)[0, :, 0]
print("S =", np.round(S_hand, 1), "| first step with S > 4:", int(np.argmax(S_hand > 4)) + 1)
""")
md(r"""
## Key plot: z and S of the two healthy validation packs (fold 0)

σ(n) comes from the 8 training packs of fold 0 only. (a) z of all cells of both validation packs; (b) S of all cells
with the start value k = 0.5.
""")
code(r"""
# ===== SET HERE: start value of the tolerance k (tuned in section 6) =====
HP["k"] = 0.5
""")
code(r"""
z_val = standardize(d_trv[val_packs], sigma_f0)
S_val = cusum(z_val, HP["k"], cut_trv[val_packs])

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for i, p in enumerate(val_packs):
    col = [TEAL, ORANGE][i]
    axes[0].plot(cycles, z_val[i], color=col, lw=0.6, alpha=0.7)
    axes[1].plot(cycles, S_val[i], color=col, lw=0.8, alpha=0.8)
    axes[1].plot([], [], color=col, label=str(names_trv[p]))
axes[0].axhline(HP["k"], color="k", ls="--", lw=1, label=f"k = {HP['k']}")
axes[0].set_ylabel("z [healthy σ]"); axes[0].set_title("(a) standardized change z", loc="left"); axes[0].legend(fontsize=8)
axes[1].set_ylabel("S"); axes[1].set_title(f"(b) CUSUM S per cell, k = {HP['k']}", loc="left"); axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("cycle")
plt.tight_layout(); save(fig, "step4_cusum_val"); plt.show()

score_val, _ = pack_score(S_val)
for i, p in enumerate(val_packs):
    print(f"{names_trv[p]}: largest S = {score_val[i].max():.1f} (cycle {score_val[i].argmax() + 1})")
""")
md(r"""
**What we see**
- (a) Most z values lie between −2 and 2. But in pack 02 a few healthy cells stay above k = 0.5 in almost every cycle
  (z of 1 to 4): they drift slowly and steadily away from their start, although the pack is healthy.
- (b) For these cells S grows almost linearly, up to about 155 at cycle 100; in pack 09 S stays near 0. CUSUM
  does exactly what it is built for, it adds up a small lasting shift. On our data healthy cells also have such
  shifts, so the alarm limit h must lie above them (section 5), and a larger tolerance k could keep the healthy S
  small (section 6).
""")
