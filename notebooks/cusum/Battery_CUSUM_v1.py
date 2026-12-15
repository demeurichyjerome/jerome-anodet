#!/usr/bin/env python
# coding: utf-8

# # Detecting accelerated aging in Li-ion battery packs with CUSUM (Model 4, method not from the course)
# 
# **Dataset 7.** Each pack has 10 cells in series, 100 discharge cycles, 80 time steps per cycle: one pack current and
# 10 cell voltages. The 10 training packs are all normal; the test set has 5 normal and 5 abnormal packs, where one cell
# ages faster. Labels exist only per pack.
# 
# **Approach.** A faster-aging cell is only slightly worse than its neighbours at first, but in *every* cycle. A
# threshold per cycle (Model 0, Model 1) has no memory and misses such a small, lasting shift for a long time.
# **CUSUM** (cumulative sum, Page 1954) is a change-point detector: it adds up small deviations from cycle to cycle and
# raises an alarm when the sum is large enough. CUSUM was not covered in the course; it is our "new" method.
# 
# As in the other models we have no faulty training data, so this is **novelty detection** (L5): all reference values
# and the alarm limit come from healthy packs only.
# 
# **Questions**
# 1. Can we tell abnormal from normal packs?
# 2. How early (which cycle) is the first alarm, at a fixed false-alarm rate?
# 3. Which cell is responsible, and when did its change start?
# 
# **Content:** 1 data · 2 the feature · 3 baseline and spread per age · 4 the CUSUM · 5 alarm limit h ·
# 6 choosing the tolerance k · 7 final setting · 8 test · 9 summary

# ## Imports

# In[1]:


import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

# Fix the random seed so that every run gives the same numbers (important for the presentation).
SEED = 42
np.random.seed(SEED)

# Colours of our slides and a helper that saves every figure for the presentation (as in Model 0, 1 and 3)
TEAL, TEAL_LIGHT, ORANGE, DARK, GREY = "#1C8C8C", "#8FD0CF", "#E07A1F", "#18252F", "#5B6770"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
FIG_DIR = "figures_model4"
os.makedirs(FIG_DIR, exist_ok=True)


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))

# All settings are collected in this dictionary. They are set where they are used, in the cells marked "SET HERE".
HP = {}


# # 1. Load the data
# 
# We load the arrays prepared by the course loader, with the same loading cell as Model 0, 1 and 3.
# `I` is the pack current (packs, cycles, 80), `V` the 10 cell voltages (packs, cycles, 80, 10), `meta` the pack names
# with the label.

# In[2]:


# Where are the .npy files? Same places as in the notebooks of Model 0, 1 and 3, checked in this order:
# 1. on your own computer, 2. uploaded into Colab (Files panel), 3. anywhere in your Google Drive, 4. download
CANDIDATES = [
    os.path.join("Dataset", "07-Battery_AD", "Data_short_version", "data_array_80"),
    "/content",
    "/content/drive/MyDrive/ANODET/data_array_80",
]
DATA_DIR = next((d for d in CANDIDATES if os.path.exists(os.path.join(d, "I_train_val.npy"))), None)
if DATA_DIR is None and os.path.exists("/content"):       # in Colab: search your whole Google Drive
    from google.colab import drive
    drive.mount("/content/drive")
    hits = glob.glob("/content/drive/MyDrive/**/I_train_val.npy", recursive=True)
    DATA_DIR = os.path.dirname(hits[0]) if hits else None
if DATA_DIR is None:                                      # last try: download our shared Drive folder
    import gdown
    gdown.download_folder("https://drive.google.com/drive/folders/1szHa6KKKOFW9g2nm0vF89uoHcuAS4Vjt",
                          output="battery_data", quiet=True)
    hits = glob.glob("battery_data/**/I_train_val.npy", recursive=True)
    DATA_DIR = os.path.dirname(hits[0]) if hits else None
if DATA_DIR is None:
    raise FileNotFoundError("Data not found. In Colab: upload the 6 .npy files with the Files panel on the left, "
                            "or put them anywhere in your Google Drive, then run this cell again.")
print("Using data from:", DATA_DIR)


# In[3]:


def load_split(split):
    # Returns current I, voltages V and pack names for one split ("train_val" or "test").
    I = np.load(os.path.join(DATA_DIR, f"I_{split}.npy"))
    V = np.load(os.path.join(DATA_DIR, f"V_{split}.npy"))
    names = np.load(os.path.join(DATA_DIR, f"meta_{split}.npy"), allow_pickle=True)
    return I, V, names


I_trv, V_trv, names_trv = load_split("train_val")
I_test, V_test, names_test = load_split("test")

# Pack label from the name: 1 = abnormal (contains an accelerated-aging cell), 0 = normal.
y_trv = np.array(["abnormal" in str(n) for n in names_trv], dtype=int)
y_test = np.array(["abnormal" in str(n) for n in names_test], dtype=int)

n_packs, n_cycles, n_steps, n_cells = V_trv.shape
cycles = np.arange(1, n_cycles + 1)          # cycle numbers 1 ... 100 for plots (as in Model 0/1)
print("train_val  I:", I_trv.shape, " V:", V_trv.shape, " abnormal packs:", y_trv.sum())
print("test       I:", I_test.shape, " V:", V_test.shape, " abnormal packs:", y_test.sum())
print()
for n, y in zip(names_test, y_test):
    print(f"  {n:<20s} label = {y}")


# ### Sanity checks
# 
# We check for missing values and plausible ranges, and count the cycles where the tester stops the discharge early
# (current drops to 0 A). In these early-stop cycles CUSUM does not add anything (see section 4).

# In[4]:


def early_stop_mask(I):
    # (packs, cycles): True if the current hits 0 A inside the window
    return (I == 0).any(axis=2)


for split, I, V in [("train_val", I_trv, V_trv), ("test", I_test, V_test)]:
    print(f"{split:<10s} NaNs: {np.isnan(V).sum() + np.isnan(I).sum()}"
          f" | I range {I.min():.2f} to {I.max():.2f} A"
          f" | V range {V.min():.3f} to {V.max():.3f} V"
          f" | cycles with early stop: {early_stop_mask(I).sum()}")


# # 2. The feature: how far does a cell lie below its pack?
# 
# CUSUM needs **one number per cell and cycle**. All cells of a pack carry the same current, so the load profile
# cancels when we compare a cell with the **median of its pack** at the same time step (Model 0 and 1 use the same
# idea). The median, not the mean, because a faulty cell would pull the mean towards itself.
# 
# **Feature x** = mean over the time steps with current of (cell voltage − pack median), in mV. Negative = the cell is
# weaker than its pack. It does not depend on the cell position, so the shortcut "the faulty cell is always cell 0"
# cannot be learned.

# In[5]:


def cell_feature(I, V):
    # I: (packs, cycles, steps), V: (packs, cycles, steps, cells) -> x: (packs, cycles, cells) in mV
    dev = V - np.median(V, axis=3, keepdims=True)                 # deviation from the pack median per time step
    on = (I > 0)[..., None]                                       # only time steps with current
    return 1000.0 * (dev * on).sum(axis=2) / np.maximum(on.sum(axis=2), 1)


x_trv = cell_feature(I_trv, V_trv)
x_test = cell_feature(I_test, V_test)
print("x train_val:", x_trv.shape, "| x test:", x_test.shape)
print(f"healthy training packs: x from {x_trv.min():.1f} to {x_trv.max():.1f} mV")


# ## Key plot: one cycle and the feature over the life of two healthy packs
# 
# (a) One late cycle of a healthy training pack: deviation of every cell from the pack median per time step.
# (b), (c) The feature x of all 10 cells over the 100 cycles for two healthy training packs.

# In[6]:


EXAMPLE_PACKS, EXAMPLE_CYCLE = [0, 1], 90

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
ax = axes[0]
p = EXAMPLE_PACKS[0]
dev = 1000 * (V_trv[p, EXAMPLE_CYCLE] - np.median(V_trv[p, EXAMPLE_CYCLE], axis=1, keepdims=True))
ax.plot(dev, lw=1)
ax.axhline(x_trv[p, EXAMPLE_CYCLE].min(), color="k", ls=":", lw=1, label="x of the lowest cell")
ax.set_xlabel("time step"); ax.set_ylabel("V − pack median [mV]")
ax.set_title(f"(a) {names_trv[p]}, cycle {EXAMPLE_CYCLE + 1}", loc="left"); ax.legend(fontsize=8)
for ax, p, tag in zip(axes[1:], EXAMPLE_PACKS, "bc"):
    ax.plot(cycles, x_trv[p], lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("cycle"); ax.set_ylabel("feature x [mV]")
    ax.set_title(f"({tag}) {names_trv[p]}: x of all 10 cells", loc="left")
plt.tight_layout(); save(fig, "step2_feature"); plt.show()

start = x_trv[:, :10].mean(axis=1)                      # mean x of every cell in cycles 1-10
print(f"mean x in cycles 1-10, over all healthy cells: from {start.min():.1f} to {start.max():.1f} mV")
print(f"spread (std) of x over all healthy cells: cycles 1-10 {x_trv[:, :10].std():.1f} mV,"
      f" cycles 91-100 {x_trv[:, 90:].std():.1f} mV")


# **What we see**
# - (a) Even in a healthy pack the cells spread by up to ±30 mV at high current in a late cycle; the feature x
#   summarises every cell into one number per cycle (dotted line: x of the lowest cell, about −8 mV).
# - (b), (c) Healthy cells do **not** sit at 0. In cycles 1–10 they lie between −11 and +9 mV from their pack, come
#   together around cycle 20 and then fan out again; single healthy cells reach −30 mV late in life. A CUSUM on x would
#   add up a constant offset forever. We therefore measure every cell against **its own start** (section 3).
# - The spread of x is about 4 mV in cycles 1–10 and about 9 mV in cycles 91–100, and in between it is smaller. A fixed
#   scale does not fit all ages, so we use a **spread per age** (section 3).

# # 3. From the feature to the CUSUM input
# 
# ## 3.1 Train / validation split by pack
# 
# The spread per age is estimated from healthy packs, and the alarm limit must be checked on healthy packs that were
# **not** used for that estimate. We use the same folds as the group: `KFold(5, shuffle=True, random_state=42)` over
# the 10 training packs, 8 packs to estimate, 2 to validate. Here we use fold 0; all 5 folds come in section 5.

# In[7]:


N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(kfold.split(np.arange(n_packs)))      # list of (train pack indices, validation pack indices)

train_packs, val_packs = folds[0]
print("training packs:  ", [str(names_trv[p]) for p in train_packs])
print("validation packs:", [str(names_trv[p]) for p in val_packs])


# ## 3.2 Every cell against its own start (baseline)
# 
# From x we subtract the mean of the cell's first B cycles. The result **d = change since the start** in mV. CUSUM then
# asks "has this cell become weaker than it was?", which is exactly "does it age faster?". Assumption: a cell is healthy
# in its first B cycles. CUSUM watches a cell only from cycle B + 1 on.

# In[8]:


# ===== SET HERE: baseline =====
HP["baseline"] = 10    # B: number of first cycles that define the start level of every cell


# In[9]:


def change_since_start(x, B=None):
    # x: (packs, cycles, cells) -> d = x - mean of the first B cycles of the same cell, in mV
    B = HP["baseline"] if B is None else B
    return x - x[:, :B].mean(axis=1, keepdims=True)


d_trv = change_since_start(x_trv)
d_test = change_since_start(x_test)
cut_trv, cut_test = early_stop_mask(I_trv), early_stop_mask(I_test)


# ## 3.3 Spread of the change per age
# 
# Healthy cells also drift apart with age. We estimate the spread **σ(n)** of d in cycle n from the healthy training
# packs only, in a sliding window of 10 cycles around n (the same "per age" window as Model 1 and Model 3). Early-stop
# cycles are left out. Dividing by σ(n) gives the standardized change z, in units of "healthy spread at this age".

# In[10]:


# ===== SET HERE: per-age window =====
HP["half"] = 5         # sliding window for sigma(n): cycles n-5 ... n+4 (as in Model 1 and 3)


# In[11]:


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


# ## Key plot: change since the start and its spread per age (fold 0, training packs)
# 
# (a) d of all cells of the 8 training packs (grey) with the band ±2σ(n). (b) σ(n) compared with one fixed σ for all
# cycles.

# In[12]:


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


# **What we see**
# - (a) After the baseline the healthy cells start at 0 and fan out slowly; the band follows this fan.
# - (b) σ(n) grows from about 2 mV shortly after the baseline to about 13 mV at the end of life. One fixed σ would be
#   too large for young cycles (a real drift would be seen too late) and too small for old cycles (healthy drift would
#   give false alarms). We keep **σ per age**.

# # 4. The CUSUM
# 
# For every cell we keep a running sum S, starting at 0 after the baseline:
# 
# S(n) = max(0, S(n−1) + z(n) − k), alarm when S(n) > h.
# 
# - z(n) is the standardized change of cycle n (positive = weaker than at the start);
# - **k (tolerance)** is subtracted every cycle: S only grows if z is larger than k on average. Rule of thumb: k = half of
#   the shift we want to detect (shift 1σ → k = 0.5);
# - max(0, …) resets S when the cell is normal again, so good cycles cannot be "saved up";
# - **h (alarm limit)** is how much evidence we collect before the alarm.
# 
# **Early-stop cycles:** S keeps its value (no new evidence, no alarm), the same rule as "no alarm in early-stop
# cycles" in Model 1 and 3.
# 
# **Pack score** = the largest S of its 10 cells; the cell with the largest S answers question 3. Note the names: in
# the group frame the alarm limit is called k; here the limit is **h** and k is the tolerance.

# In[13]:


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


# ### Check with the hand example from our theory notes
# 
# z = 0.3, −0.8, 1.2, 0.9, 1.4, 0.2, 1.1, 1.6, 1.3 with k = 0.5 must give S = 0, 0, 0.7, 1.1, 2.0, 1.7, 2.3, 3.4, 4.2,
# so with h = 4 the alarm comes in step 9.

# In[14]:


z_hand = np.array([0.3, -0.8, 1.2, 0.9, 1.4, 0.2, 1.1, 1.6, 1.3]).reshape(1, -1, 1)
S_hand = cusum(z_hand, k=0.5, cut=np.zeros((1, 9), bool), start=0)[0, :, 0]
print("S =", np.round(S_hand, 1), "| first step with S > 4:", int(np.argmax(S_hand > 4)) + 1)


# ## Key plot: z and S of the two healthy validation packs (fold 0)
# 
# σ(n) comes from the 8 training packs of fold 0 only. (a) z of all cells of both validation packs; (b) S of all cells
# with the start value k = 0.5.

# In[15]:


# ===== SET HERE: start value of the tolerance k (tuned in section 6) =====
HP["k"] = 0.5


# In[16]:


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


# **What we see**
# - (a) Most z values lie between −2 and 2. But in pack 02 a few healthy cells stay above k = 0.5 in almost every cycle
#   (z of 1 to 4): they drift slowly and steadily away from their start, although the pack is healthy.
# - (b) For these cells S grows almost linearly, up to about 155 at cycle 100; in pack 09 S stays near 0. CUSUM
#   does exactly what it is built for, it adds up a small lasting shift. On our data healthy cells also have such
#   shifts, so the alarm limit h must lie above them (section 5), and a larger tolerance k could keep the healthy S
#   small (section 6).

# # 5. The alarm limit h from healthy packs only
# 
# Every training pack gets an honest healthy CUSUM from the fold where it was held out: σ(n) comes from the other 8
# packs, the pack itself never contributes. This gives 10 held-out healthy pack scores. The alarm limit is
# 
# **h = highest held-out healthy pack score** (over all packs and cycles), no margin, the same rule as "one k" in
# Model 3. A per-age limit is not needed: the age is already handled by σ(n), and S is a sum, not one cycle.

# In[17]:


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


# ## Key plot: held-out healthy pack scores and the alarm limit h

# In[18]:


fig, ax = plt.subplots(figsize=(9, 4))
for p in range(n_packs):
    ax.plot(cycles, cv_clean[p], color=GREY, lw=0.8, alpha=0.8)
ax.axhline(h_start, color=TEAL, lw=2, label=f"h = {h_start:.1f}")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score = largest S"); ax.set_title(f"k = {HP['k']}", loc="left")
ax.legend()
plt.tight_layout(); save(fig, "step5_h_start"); plt.show()
print("largest S per held-out pack:", np.round(cv_clean.max(axis=1), 1))


# **What we see:** with k = 0.5, 9 of the 10 held-out healthy packs build up a large S (largest S between 22 and 155);
# only pack 09 stays near 0. Pack 02 sets h = 154.5. Because S is a sum, one healthy cell with a long, slow drift is
# enough to push h up, and a high h delays every alarm. The estimated false-alarm rate (0.9 % of cycles) is low only
# because h is so high. Section 6 checks whether a larger tolerance k helps.

# # 6. Choosing the tolerance k
# 
# **Problem.** k decides which shift CUSUM looks for, but we have no faulty training data to measure how early an
# anomaly is found, and the test packs must stay untouched.
# 
# **Solution (L12, physics-informed augmentation, as in Model 3 v15).** In every held-out pack one random cell gets an
# extra, slowly growing resistance (0 → 20 mΩ over the 100 cycles): its voltage drops by ΔR(n) · I. This mimics a
# faster-aging cell. h always comes from the **clean** held-out packs (section 5); the synthetic fault is used only to
# compare the candidates.
# 
# **Metrics** (5-fold CV, one change at a time, as in NB 09b):
# - **first alarm** of the 10 faulty held-out packs (mean ± std; lower = better);
# - **estimated false alarms** on a new healthy pack (leave one pack out, % of cycles; lower = better).

# In[19]:


# ===== SET HERE: size of the synthetic fault =====
HP["delta_r_max"] = 0.020    # extra resistance of the faulty cell in the last cycle, in Ohm (20 mOhm)


# In[20]:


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


# ## 6.1 Experiment 1: tolerance k

# In[21]:


CANDIDATES = [0.5, 1.0, 2.0, 2.5, 3.0, 4.0]          # <- SET HERE: tolerances k to compare
exp_k = run_candidates({f"k = {k}": (k, HP["baseline"]) for k in CANDIDATES})
save(plot_experiment(exp_k, "Experiment 1: tolerance k (5-fold CV, synthetic fault 20 mΩ)"), "step6_exp_k")


# **What we see:** with k ≤ 1 the healthy drifting cells build up S of 110 to 155, so h is high and the synthetic fault
# is found only around cycle 70 to 74. From k = 2 on h falls fast: k = 2.5 gives h = 2.1, the earliest synthetic alarm
# (41.9 ± 31.1) and 0.1 % estimated false alarms; k = 3 and 4 are about the same (44.4 and 48.5). The large spread comes
# from the random fault cell: 2 of the 10 faulty packs are never alarmed with any k, because there the 20 mΩ fault is
# smaller than the healthy drift of that cell. We take **k = 2.5**. Meaning: S only grows when a cell lies more than
# 2.5 healthy σ below its start, so on our data CUSUM works close to a threshold with a short memory.

# In[22]:


# ===== ENTER BY HAND: best tolerance k from the plot above =====
CHOSEN_K = 2.5


# ## 6.2 Experiment 2: baseline length B
# 
# A short baseline is noisy (the start level of a cell is estimated from few cycles); a long baseline starts the
# watch later and may already contain the beginning of the drift.

# In[23]:


CANDIDATES = [5, 10, 20]                          # <- SET HERE: baseline lengths to compare
exp_b = run_candidates({f"B = {B}": (CHOSEN_K, B) for B in CANDIDATES})
save(plot_experiment(exp_b, f"Experiment 2: baseline length B (k = {CHOSEN_K})"), "step6_exp_b")


# **What we see:** the three baselines are close: B = 5 gives 45.3 ± 29.2, B = 10 41.9 ± 31.1 and B = 20 40.9 ± 23.7,
# with 0.2, 0.1 and 0.5 % estimated false alarms. The error bars overlap. B = 20 is a little earlier on the synthetic
# fault but watches a cell only from cycle 21 on and has more false alarms. We keep **B = 10**.

# In[24]:


# ===== ENTER BY HAND: best baseline length B from the plot above =====
CHOSEN_B = 10
HP["k"], HP["baseline"] = CHOSEN_K, CHOSEN_B


# **Limitation:** the synthetic fault (20 mΩ, linear) only adds resistance and is a guess of the real anomaly. It is
# used only to compare k and B; the alarm limit itself comes from clean healthy packs.
# 
# # 7. Final setting, frozen before testing
# 
# - σ(n) from all 10 training packs; the baseline of every test cell from its own first B cycles;
# - h = highest held-out healthy pack score with the chosen k and B (section 5), no margin;
# - an alarm is "score / h > 1", the same normalization as in Model 0, 1 and 3.
# 
# **Overlap of the validation data:** the same held-out packs were used to choose k and B (with the synthetic fault)
# and to set h. A clean separation would need nested cross validation; the untouched test packs in section 8 check
# whether the setting holds.

# In[25]:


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


# **What we see:** with k = 2.5 the held-out healthy pack scores are 0 in most cycles and show short peaks only; they
# die out again because the reset max(0, …) works. The highest peak (2.1, around cycle 83) sets h. Estimated false
# alarms on a new healthy pack: 0.1 % of cycles.

# # 8. Test: evaluation as in Model 0, 1 and 3
# 
# Only now are the test packs used, once, with the frozen setting. The evaluation functions are copied unchanged from
# the Model 0/1 notebooks: confusion matrix per pack, first alarm, AMOC.

# In[26]:


S_test = cusum(standardize(d_test, sigma_all), HP["k"], cut_test)
test_raw, worst_cell = pack_score(S_test)
test_scores = {"CUSUM": test_raw / H}                       # normalized: alarm if > 1


# In[27]:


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


# In[28]:


rows = []
for name, s in test_scores.items():
    TP, TN, FP, FN = calculate_confusion_matrix(y_test, s.max(axis=1) > 1)
    rows.append({"model": name, "TP": TP, "FN": FN, "FP": FP, "TN": TN,
                 "first alarm (abnormal packs)": list(first_alarms(s[y_test == 1], 1)),
                 **{k: v for k, v in amoc_summary(s, y_test, 1).items() if k != "k"}})
results = pd.DataFrame(rows)
results.round(1)


# ## Key plot: test scores against h, and AMOC curve
# 
# (a) The 10 test packs against the frozen limit h. (b) AMOC: for every possible limit, false alarms on normal test
# cycles (x) vs. mean first alarm of the abnormal packs (y); the dot is our operating point.

# In[29]:


fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ax = axes[0]
for i in range(len(names_test)):
    ax.plot(cycles, test_raw[i], color=ORANGE if y_test[i] else GREY, lw=1, alpha=0.8)
ax.axhline(H, color=TEAL, lw=2, label=f"h = {H:.1f}")
ax.plot([], [], color=ORANGE, label="abnormal test packs"); ax.plot([], [], color=GREY, label="normal test packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score = largest S"); ax.set_title("(a) Test packs", loc="left")
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(bottom=0); ax.legend()
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=[TEAL], ax=axes[1])
axes[1].set_title("(b) AMOC", loc="left")
plt.tight_layout(); save(fig, "step8_test_amoc"); plt.show()


# **What we see**
# - All 5 abnormal packs are flagged, at cycles 14, 14, 15, 15 and 14 (mean 14.4). After the alarm their S keeps
#   growing to 40 to 130, 20 to 60 times h: the drift lasts and CUSUM adds it up.
# - 2 of the 5 normal packs also cross h once (test_normal_05 at cycle 38, test_normal_04 at cycle 75), so 5 TP, 2 FP.
#   Both peaks are only 1.09 and 1.14 times h and die out again after a few cycles. In % of normal test cycles this is
#   0.4 %, close to the 0.1 % estimated in section 7.
# - (b) The AMOC is almost flat: at 0 % false alarms the mean first alarm is 14.8, at ≤ 1 % 13.4. The abnormal packs
#   rise so steeply after cycle 12 that the exact h hardly changes the first alarm.
# - A margin above h (for example 1.2 × h) would have removed both false alarms, but we read this from the test packs,
#   so we do not change the setting here; it is a point for the discussion.

# ## Which cell, and when did the change start?
# 
# CUSUM gives two extra answers. **Which cell:** the cell with the largest S at the first alarm. **Start of the change:**
# the last cycle before the alarm in which S of that cell was still 0, plus one (theory notes, hand example).
# 
# ## Key plot: S of all cells in the five abnormal test packs

# In[30]:


abn = np.where(y_test == 1)[0]
fig, axes = plt.subplots(1, len(abn), figsize=(17, 3.4), sharey=True)
rows = []
for ax, i in zip(axes, abn):
    fa = first_alarms(test_scores["CUSUM"][[i]], 1)[0]
    cell = worst_cell[i, fa - 1] if fa <= n_cycles else None
    for c in range(n_cells):
        ax.plot(cycles, S_test[i, :, c], color=ORANGE if c == cell else GREY, lw=1.5 if c == cell else 0.7)
    ax.axhline(H, color=TEAL, lw=1.5)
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


# **What we see:** in all 5 abnormal packs the alarm cell is cell 0, the right one. Before the alarm only this cell
# builds up S; in test_abnormal_02 a second cell rises later but stays well below cell 0. The estimated start of the
# change is cycle 11 to 13, one to three cycles after the end of the baseline: the drift is there as soon as CUSUM starts
# watching, so the real start may be even earlier (the baseline of cycles 1–10 cannot see it).

# ## Summary figure for the slides: ROC/PRC vs. AMOC

# In[31]:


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
ax_t.set_title("Model 4: CUSUM on the test packs", loc="left", color=ORANGE, fontsize=14, fontweight="bold")
table = ax_t.table(cellText=summary.reset_index().values,
                   colLabels=["variant", "AUROC\nper pack", "AUROC\nper cycle", "first alarm\nat h", "first alarm\n≤ 1 % FA"],
                   loc="center", cellLoc="center")
table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2.2)
plot_amoc({n: amoc_curve(s, y_test) for n, s in test_scores.items()},
          {n: amoc_point(s, y_test, 1) for n, s in test_scores.items()}, colours=[TEAL], ax=ax)
ax.plot([], [], "o", color=DARK, label="operating point (h from cross-validation)")
ax.legend(fontsize=10)
ax.set_title("AMOC: earliness vs false alarms (Model 4: CUSUM)", fontweight="bold")
plt.tight_layout(); save(fig, "step8_summary_amoc"); plt.show()


# **What we see:** per pack CUSUM reaches AUROC = 1; per cycle 0.94, the same level as Model 3 (0.92 and 0.94). As
# for the other models the ROC values cannot show the difference that matters: how early, at which false-alarm rate.

# ## Export for the group comparison

# In[32]:


os.makedirs("results", exist_ok=True)
np.savez("results/scores_model4_CUSUM.npz", test_raw=test_raw, h=H, cv_scores=cv_scores, sigma=sigma_all,
         test_names=names_test, y_test=y_test, config=str({"k": HP["k"], "baseline": HP["baseline"]}))
print("saved results/scores_model4_CUSUM.npz")


# # 9. Summary and discussion
# 
# - **Result:** with k = 2.5, B = 10 and h from held-out healthy packs (no margin) CUSUM flags all 5 abnormal packs at
#   cycle 14 to 15 (mean 14.4) and always points to cell 0; it also gives the start of the change (cycle 11 to 13).
#   2 of 5 normal packs get one short false alarm each, just above h (0.4 % of normal test cycles).
# - **Main message:** CUSUM is built for a small, lasting shift. On our data healthy cells also drift slowly and
#   steadily away from their start, so a small tolerance k adds up healthy drift and forces a very high h. The CV chose
#   a large k = 2.5, which makes CUSUM close to a threshold with a short memory.
# - **Assumptions that do not hold:** a constant healthy level (cells age) and independent values from cycle to cycle
#   (a drifting cell stays low). Baseline per cell and σ per age repair part of this; the textbook ARL values do not
#   apply, which is why h comes from the healthy packs.
# - **What CUSUM adds** over Model 0/1/3: a simple, explainable rule with an estimated start of the change; no
#   training except σ(n).
# - **Limitations:** only 10 healthy packs for h; k and B chosen with a synthetic fault (20 mΩ, linear), which is a
#   guess of the real anomaly; the same held-out packs choose k and B and set h (no nested CV); the baseline assumes
#   that every cell is healthy in its first 10 cycles; only a shift of the mean is seen, not a change of the curve shape.
# - **For the group comparison:** compare the AMOC numbers (first alarm 14.4, 0.4 % false alarms) with Model 1 and 3.
