# %% [markdown]
# # Detecting accelerated aging in Li-ion battery packs with a causal 1D-CNN
#
# **Dataset 7** (AI for Anomaly Detection, ZHAW). Each pack has 10 cells in series. For every pack we have 100 discharge
# cycles; each cycle is cut to 80 time steps of current $I(t)$ (one value per pack, because the cells are in series)
# and 10 cell voltages $V_c(t)$.
#
# **Task.** The 10 training packs are all normal. The test set has 5 normal and 5 abnormal packs, where one cell ages
# faster than its neighbours. Labels exist only per pack (no cell label, no cycle label, no onset).
# Because we have no faulty examples for training, this is a **novelty detection** problem (L5):
# learn how a healthy cell reacts to the load, and use the deviation from that as anomaly score.
#
# **Method: regression residual (L7) with a causal 1D-CNN (L9).** A model learns to predict the cell voltage from the
# current history. On healthy cells the prediction is good. A cell that ages faster has a higher internal resistance,
# so under load its voltage drops more than predicted: the **residual** measured − predicted becomes negative.
#
# **Questions we want to answer**
# 1. Can we tell abnormal from normal packs?
# 2. *How early* (in which cycle) does the CNN raise the first alarm, at a fixed false-alarm rate?
# 3. Which cell is responsible?
#
# ## Content
# 1. Load the data, check it, and look at what drives the voltage.
# 2. Input and target of the regression (window of current history).
# 3. The causal 1D-CNN: build and train it on the training packs.
# 4. Check the model: learning curves and residuals.
# 5. From the residual to an anomaly score per cell, cycle and pack.
# 6. Threshold on healthy validation data and evaluation on the test packs.

# %% [markdown]
# ## Imports

# %%
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fix the random seed so that every run gives the same numbers (important for the presentation).
SEED = 42
np.random.seed(SEED)

# Colours of our slides and a helper that saves every figure for the presentation (as in Model 0 and 1)
TEAL, TEAL_LIGHT, ORANGE, DARK, GREY = "#1C8C8C", "#8FD0CF", "#E07A1F", "#18252F", "#5B6770"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
FIG_DIR = "figures_model3"
os.makedirs(FIG_DIR, exist_ok=True)


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))

# All settings are collected in this dictionary. They are set where they are used, in the cells marked
# "SET HERE" (window: section 3, network and training: section 4, threshold: section 5, experiments: section 6).
HP = {}

# %% [markdown]
# # 1. Load the data
#
# The arrays were prepared by the course loader (`Dataset07_Battery_data_Loader.ipynb`) and are stored in our shared
# Google Drive folder. The loading cell is the same as in the notebooks of Model 0 and Model 1.
#
# Files we need (window = 80 time steps):
#
# | file | shape | meaning |
# |---|---|---|
# | `I_<split>.npy` | (packs, cycles, 80) | pack current in A, shared by all cells |
# | `V_<split>.npy` | (packs, cycles, 80, 10) | voltage of each of the 10 cells in V |
# | `meta_<split>.npy` | (packs,) | pack names, they contain the label (`normal` / `abnormal`) |

# %%
# Where are the .npy files? Same places as in the notebooks of Model 0 and 1, checked in this order:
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

# %%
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

# %% [markdown]
# ### Sanity checks
#
# Before modelling: are there missing values, and are the value ranges physically plausible?
# A Li-ion cell should stay between about 2.5 V (fully discharged) and 4.2 V (full).
# We also count cycles in which the current drops to 0 A: the tester stops a discharge early when one cell reaches its
# lower voltage limit. These cycles will need special care later (the CNN would see "no load" and predict a high voltage).

# %%
for split, I, V in [("train_val", I_trv, V_trv), ("test", I_test, V_test)]:
    early_stop = (I == 0).any(axis=2)          # (packs, cycles): True if the current hits 0 A inside the window
    print(f"{split:<10s} NaNs: {np.isnan(V).sum() + np.isnan(I).sum()}"
          f" | I range {I.min():.2f} to {I.max():.2f} A"
          f" | V range {V.min():.3f} to {V.max():.3f} V"
          f" | cycles with early stop: {early_stop.sum()} of {early_stop.size}")

# %% [markdown]
# # 2. What drives the cell voltage?
#
# The CNN will predict the voltage from the current. Before building it we check with two plots that this makes sense,
# and which inputs it needs.
#
# ## Key plot: one cycle, and voltage vs. current over the whole life of the packs
#
# **Why this plot?**
# - **(a), (b)** One late cycle of a normal training pack and of an abnormal test pack: current on top, the 10 cell
#   voltages below. Does the voltage follow the current steps? Is one cell visibly different?
# - **(c)** Mean voltage of the 10 cells vs. the current at the same time step, for all training packs, coloured by
#   cycle number. If the voltage depended only on the current, all points of one current level would lie on top of each
#   other. A spread with the cycle colour means the model also needs the **age** (cycle number); a spread inside one
#   colour means it needs the **history** within the cycle (removed charge, relaxation after a step).
# - **(d)** How fast does the voltage react to a current step? We correlate the change of current $\Delta I(t)$ with
#   the change of voltage $\Delta V(t+\text{lag})$ for different lags. This tells us how far back the CNN must look.

# %%
def plot_pack_cycle(ax_i, ax_v, I, V, n_pack, n_cycle, title, highlight=None):
    # ax_i: axis for the current, ax_v: axis for the cell voltages; highlight = cell index drawn in red
    t = np.arange(I.shape[2])
    ax_i.step(t, I[n_pack, n_cycle], where="post", color="k")
    ax_i.set_ylabel("Current [A]")
    ax_i.set_title(title)
    for c in range(V.shape[3]):
        if c == highlight:
            continue
        ax_v.plot(t, V[n_pack, n_cycle, :, c], color="tab:blue", lw=0.8, alpha=0.6)
    if highlight is not None:
        ax_v.plot(t, V[n_pack, n_cycle, :, highlight], color="tab:red", lw=1.5, label=f"cell {highlight} (lowest mean)")
        ax_v.legend(fontsize=8, loc="lower left")
    ax_v.set_ylabel("Voltage [V]")
    ax_v.set_xlabel("Time step")


EXAMPLE_CYCLE = 90
abnormal_pack = int(np.where(y_test == 1)[0][0])     # first abnormal test pack

fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 2, 3])
ax_i0, ax_i1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax_v0, ax_v1 = fig.add_subplot(gs[1, 0], sharex=ax_i0), fig.add_subplot(gs[1, 1], sharex=ax_i1)
for ax_i, ax_v, I, V, p, name, letter in [
        (ax_i0, ax_v0, I_trv, V_trv, 0, names_trv[0], "a"),
        (ax_i1, ax_v1, I_test, V_test, abnormal_pack, names_test[abnormal_pack], "b")]:
    lowest = int(np.argmin(V[p, EXAMPLE_CYCLE].mean(axis=0)))
    plot_pack_cycle(ax_i, ax_v, I, V, p, EXAMPLE_CYCLE, f"({letter}) {name}, cycle {EXAMPLE_CYCLE}", highlight=lowest)

# (c) mean cell voltage vs current, all training packs, cycles without early stop
ax = fig.add_subplot(gs[2, 0])
ok = ~(I_trv == 0).any(axis=2)                                   # (packs, cycles)
v_mean = V_trv.mean(axis=3)[ok].reshape(-1)                      # (n, ) in V
i_flat = I_trv[ok].reshape(-1)
cyc_flat = np.broadcast_to(np.arange(n_cycles)[None, :, None], I_trv.shape)[ok].reshape(-1)
rng = np.random.default_rng(SEED)
idx = rng.choice(len(v_mean), 20000, replace=False)              # subsample, otherwise the plot is too slow
sc = ax.scatter(i_flat[idx] + rng.normal(0, 0.05, len(idx)), v_mean[idx], c=cyc_flat[idx], s=2, cmap="viridis", alpha=0.5)
ax.set_xlabel("Current I(t) [A] (small jitter added)")
ax.set_ylabel("Mean cell voltage [V]")
ax.set_title("(c) Mean cell voltage vs. current, training packs")
plt.colorbar(sc, ax=ax, label="Cycle")

# (d) correlation between current change and voltage change at different lags
ax = fig.add_subplot(gs[2, 1])
dI = np.diff(I_trv[ok], axis=1)                                  # (n_cycles_ok, 79)
dV = np.diff(V_trv.mean(axis=3)[ok], axis=1)
lags = np.arange(0, 6)
corr = [np.corrcoef(dI[:, :dI.shape[1] - L].ravel(), dV[:, L:].ravel())[0, 1] for L in lags]
ax.bar(lags, corr, color="tab:blue")
for L, c in zip(lags, corr):
    ax.text(L, c - 0.04 if c < 0 else c + 0.02, f"{c:.2f}", ha="center", fontsize=8)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Lag (time steps): voltage change at t + lag")
ax.set_ylabel("corr( ΔI(t), ΔV(t + lag) )")
ax.set_title("(d) How fast does the voltage react to a current step?")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Think
# - (a), (b): Does every current step up give a voltage drop? Can you see the abnormal cell in a single raw cycle, or is
#   the difference small compared with the load effect?
# - (c): For one current level, how wide is the spread of the voltage? Is the spread ordered by colour (cycle), so that
#   the CNN needs the cycle number as input? What else could explain the spread inside one colour?
# - (d): At which lag is the correlation strongest? What does that mean for the window length and the causal padding of
#   the CNN (the model may only look at the past)?

# %% [markdown]
# # 3. Input and target of the regression
#
# **Idea (L7, regression residual).** We learn a function $f$ that predicts the voltage of a healthy cell at time $t$
# from what happened before:
#
# $$\hat V(t) = f\big(\text{inputs at } t-L+1, \dots, t\big), \qquad r_c(t) = V_c(t) - \hat V(t)$$
#
# $L$ is the **window length**. A cell that ages faster has a larger internal resistance, so under load its voltage is
# lower than predicted and the residual $r_c(t)$ becomes negative.
#
# ## 3.1 Train / validation split by pack
#
# We split the 10 normal train_val packs into 8 training packs and 2 validation packs. **Always by pack, never by
# cycle:** cycles of the same pack are very similar, so a cycle split would let the model see almost the same data in
# training and validation (leakage). The validation packs are used for early stopping of the CNN and later for the
# threshold. We use the same folds as the rest of the group: `KFold(5, shuffle=True, random_state=42)` over the packs.
# Here we work with the first fold; the other folds come in the hyper-parameter search.

# %%
from sklearn.model_selection import KFold

N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(kfold.split(np.arange(n_packs)))      # list of (train pack indices, validation pack indices)

train_packs, val_packs = folds[0]
test_packs = np.arange(len(names_test))
print("training packs:  ", [str(names_trv[p]) for p in train_packs])
print("validation packs:", [str(names_trv[p]) for p in val_packs])

# %% [markdown]
# ## 3.2 The three input channels
#
# Plot 2(c) showed that the current alone does not determine the voltage. We therefore give the CNN three channels at
# every position of the window:
#
# | channel | meaning | why |
# |---|---|---|
# | $I(t)$ | pack current in A | the $I \cdot R$ drop and the reaction to each step (plot 2(d): one step delay) |
# | $Q(t) = \sum_{\tau \le t} I(\tau)$ | removed charge since the start of the cycle (A × time step) | the state of charge: the open-circuit voltage falls as the cell empties (spread inside one colour in 2(c)) |
# | cycle number | 0 … 99 | the age: resistance and capacity change over life (colour order in 2(c)) |
#
# **What we do *not* give the CNN:** the cell index (the faulty cell is always cell 0, a shortcut) and the voltages of
# the other cells (the model should describe a healthy cell from the load alone).
#
# **Window length $L$ (`HP["window"]`, start value 20).** The long history is already summarised in $Q$, so the window only has
# to show the short-term dynamics: the current step (about 10 time steps) and the one before, with the relaxation.
# $L$ is a hyper-parameter: we test 10, 20 and 40 later with cross-validation, together with kernel size and depth,
# because the CNN can only use inputs inside its receptive field.
#
# **Start of the cycle.** For the first time steps the window reaches back before the cycle. We fill these positions
# with "at rest": $I = 0$, $Q = 0$, same cycle number. Time step 0 itself is the rested voltage before the current is
# applied, so we do not use it as a target ($t \ge 1$).
#
# **Early-stop cycles** (current drops to 0 A before the end) are removed from training: the model should not learn
# these special cases as normal. We still score them later.

# %%
# ===== SET HERE: input window =====
HP["window"] = 20      # L: number of past time steps the CNN sees for one prediction (plot 2(d): reaction after 1 step)

# %%
WINDOW = HP["window"]
T_START = 1      # first target time step (step 0 = rested voltage before the load)


def cnn_inputs(I, packs, window=WINDOW):
    # I: (packs, cycles, steps) -> windows (len(packs), cycles, steps - T_START, window, 3)
    # channels: current I, removed charge Q, cycle number; the window ends at the target time step t
    Ip = I[packs].astype(np.float32)
    Q = np.cumsum(Ip, axis=2)                                            # removed charge in A x time step
    cyc = np.broadcast_to(np.arange(I.shape[1], dtype=np.float32)[None, :, None], Ip.shape)
    seq = np.stack([Ip, Q, cyc], axis=-1)                                # (packs, cycles, steps, 3)
    pad = np.zeros(seq.shape[:2] + (window - 1, 3), dtype=np.float32)    # before the cycle: at rest, I = Q = 0 ...
    pad[..., 2] = seq[:, :, :1, 2]                                       # ... but the cycle number is known
    seq = np.concatenate([pad, seq], axis=2)                             # (packs, cycles, window - 1 + steps, 3)
    # index trick: row t holds the positions t-window+1 ... t of the original cycle
    idx = np.arange(T_START, I.shape[2])[:, None] + np.arange(window)[None, :]
    return seq[:, :, idx, :]


def cell_targets(V, packs):
    # V: (packs, cycles, steps, cells) -> (len(packs), cycles, steps - T_START, cells), in mV
    return V[packs][:, :, T_START:, :] * 1000.0


def early_stop_mask(I, packs):
    # True for cycles in which the current drops to 0 A (tester stopped the discharge early)
    return (I[packs] == 0).any(axis=2)


X_train = cnn_inputs(I_trv, train_packs)
X_val = cnn_inputs(I_trv, val_packs)
Y_train = cell_targets(V_trv, train_packs)
Y_val = cell_targets(V_trv, val_packs)
print("inputs  X_train:", X_train.shape, " (packs, cycles, time steps, window, channels)")
print("targets Y_train:", Y_train.shape, " (packs, cycles, time steps, cells)")
print("early-stop cycles removed from training:", early_stop_mask(I_trv, train_packs).sum(),
      "| in validation packs:", early_stop_mask(I_trv, val_packs).sum())

# %% [markdown]
# ## 3.3 One model for all cells: the target is the cell-mean voltage
#
# All 10 cells of a pack get exactly the same input (same current, same $Q$, same cycle). The CNN can therefore only
# predict *one* voltage per time step, the voltage of a "typical healthy cell". If we trained on all 10 cells, the mean
# squared error would be
#
# $$\frac{1}{10}\sum_{c=1}^{10} \big(V_c - \hat V\big)^2 = \big(\bar V - \hat V\big)^2 + \underbrace{\frac{1}{10}\sum_c (V_c - \bar V)^2}_{\text{does not depend on the model}}$$
#
# so it is minimal when $\hat V$ hits the **mean voltage of the cells** $\bar V$. Training on $\bar V$ gives the same
# model with 10× fewer samples. In the training packs all cells are healthy, so $\bar V$ is a healthy voltage.
# The residual is computed later for every cell separately.

# %%
def training_rows(X, Y, I, packs):
    # flatten to (n_samples, window, 3) and (n_samples,), cell-mean target, early-stop cycles removed
    keep = ~early_stop_mask(I, packs)                     # (packs, cycles)
    X_rows = X[keep].reshape(-1, X.shape[-2], X.shape[-1])
    y_rows = Y.mean(axis=3)[keep].reshape(-1)
    return X_rows, y_rows


Xr_train, yr_train = training_rows(X_train, Y_train, I_trv, train_packs)
Xr_val, yr_val = training_rows(X_val, Y_val, I_trv, val_packs)
print("training samples:  ", Xr_train.shape, yr_train.shape)
print("validation samples:", Xr_val.shape, yr_val.shape)

# %% [markdown]
# ## Key plot: what the CNN sees
#
# **Why this plot?** Before building the network we check that the windows are built correctly (no look into the
# future, correct padding at the start of the cycle) and that the three channels carry the information we expect.
#
# - **(a)** One cycle of a training pack: current (black) and cell-mean voltage (blue). Three example target times
#   $t$ are marked; the shaded area is the window of $L$ steps the CNN sees to predict the voltage at $t$ (red dot).
# - **(b)–(d)** The three channels of these windows. The last position of each window is the target time.
# - **(e)** Why we standardize the channels later: the raw ranges are very different ($I$ up to 5, $Q$ up to a few
#   hundred, cycle up to 99).

# %%
EXAMPLE_PACK, EXAMPLE_CYC = 0, 50                       # first training pack, a middle cycle
example_t = [5, 35, 65]                                 # target time steps to show
colors = ["tab:orange", "tab:green", "tab:purple"]
channel_names = ["Current I [A]", "Removed charge Q [A x step]", "Cycle number"]

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1])

# (a) the cycle with the windows
ax = fig.add_subplot(gs[0, :])
p_abs = train_packs[EXAMPLE_PACK]
t_all = np.arange(n_steps)
ax.step(t_all, I_trv[p_abs, EXAMPLE_CYC], where="post", color="k", lw=1)
ax.set_ylabel("Current [A]")
ax.set_xlabel("Time step")
ax_v = ax.twinx()
ax_v.plot(t_all, V_trv[p_abs, EXAMPLE_CYC].mean(axis=1), color="tab:blue", lw=1.5)
ax_v.set_ylabel("Cell-mean voltage [V]", color="tab:blue")
for t, col in zip(example_t, colors):
    ax.axvspan(t - WINDOW + 1 - 0.5, t + 0.5, color=col, alpha=0.15)
    ax_v.plot(t, V_trv[p_abs, EXAMPLE_CYC, t].mean(), "o", color="tab:red", ms=7)
    ax.text(t, 5.3, f"t = {t}", color=col, ha="center", fontsize=9)
ax.set_xlim(-WINDOW, n_steps)
ax.set_ylim(0, 5.8)
ax.set_title(f"(a) {names_trv[p_abs]}, cycle {EXAMPLE_CYC}: windows of L = {WINDOW} steps and their target (red)")

# (b)-(d) the three channels of the example windows
pos = np.arange(-WINDOW + 1, 1)                          # position in the window relative to the target time
for ch in range(3):
    ax = fig.add_subplot(gs[1, ch])
    for t, col in zip(example_t, colors):
        ax.plot(pos, X_train[EXAMPLE_PACK, EXAMPLE_CYC, t - T_START, :, ch], "o-", ms=3, color=col, label=f"t = {t}")
    ax.set_xlabel("Position in window (0 = target time t)")
    ax.set_title(f"({'bcd'[ch]}) channel: {channel_names[ch]}", fontsize=10)
    if ch == 0:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.show()

# (e) raw ranges of the channels over all training samples
for ch in range(3):
    v = Xr_train[:, -1, ch]
    print(f"(e) {channel_names[ch]:<28s} min {v.min():7.1f}   mean {v.mean():7.1f}   max {v.max():7.1f}")
print(f"    target: cell-mean voltage [mV]  min {yr_train.min():7.1f}   mean {yr_train.mean():7.1f}   max {yr_train.max():7.1f}")

# %% [markdown]
# ## Think
# - (a), (b): For $t = 5$ the window reaches back before the cycle. Is the padding ($I = 0$) what the cell really
#   experienced? Does any window contain a position *after* $t$?
# - (c): $Q$ grows during the cycle. Two windows with the same current pattern but different $Q$ should give different
#   voltages. Can you see this in (a)?
# - (d): The cycle number is constant inside a window. Why is it still useful as a sequence channel and not only as an
#   extra number?
# - (e): What would happen in training if we did not standardize the channels?

# %% [markdown]
# # 4. The causal 1D-CNN
#
# **Why a CNN (L9)?** The voltage drop is a *product* $I \cdot R(\text{age})$, and after each current step the voltage
# relaxes with a shape that depends on the state of charge. A linear model cannot learn such interactions, a neural
# network can. We use the causal 1D-CNN of notebook 09a:
# - **Convolutions** slide the same small filter (length = kernel size $k$) over the window. *Local connections* and
#   *shared weights* are a good prior for time series: a current step is recognised in the same way wherever it happens
#   in the window, with far fewer parameters than a dense network on all positions.
# - **Causal:** padding only on the left, so the output at position $t$ depends only on inputs up to $t$. Physically
#   right: the voltage cannot depend on future current.
# - **Receptive field** (L9) of $d$ conv layers (depth) with kernel size $k$ (no dilation): $R = 1 + d\,(k-1)$. Inputs older than
#   the receptive field cannot influence the prediction, even if they are in the window.
# - A filter always covers **all three channels**, so it can combine current, charge and age (the interaction
#   current × age).
# - **Head:** a linear layer on the last time step of the last convolution = the prediction for the target time $t$.
#
# **Starting configuration** (cell "SET HERE: network architecture" below): depth $d$ = 3, kernel $k$ = 5, 16 filters, no dropout → $R$ = 13
# time steps. This covers the current
# step and the relaxation after it (plot 2(d)). Window length, kernel, depth and filters are tuned later with
# cross-validation, **one change at a time** (09b).
#
# *Runtime:* one training takes roughly 20–60 s on a Colab CPU; a GPU runtime (Runtime → Change runtime type) is faster.

# %%
# ===== SET HERE: network architecture =====
HP["depth"] = 3        # d: number of causal convolution layers (depth, L9)
HP["kernel"] = 5       # k: kernel size = filter length; receptive field R = 1 + d * (k - 1)
HP["filters"] = 16     # number of filters per layer
HP["dropout"] = 0.0    # dropout after every convolution (0 = off), tested in section 4.3

# %%
import random
import time

import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


class CausalConv1d(nn.Conv1d):
    # 1D convolution that only looks at the past (from notebook 09a)
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        pad = (kernel_size - 1) * dilation                              # PyTorch pads both sides ...
        super().__init__(in_channels, out_channels, kernel_size, dilation=dilation, padding=pad)
        self.trim = pad

    def forward(self, x):
        z = super().forward(x)
        return z if self.trim == 0 else z[:, :, :-self.trim]            # ... so we cut the right side away


class CNNRegressor(nn.Module):
    def __init__(self, n_inputs=3, filters=16, kernel=5, depth=3, dropout=0.0):
        super().__init__()
        blocks, ch = [], n_inputs
        for _ in range(depth):
            blocks += [CausalConv1d(ch, filters, kernel), nn.ReLU(), nn.Dropout(dropout)]
            ch = filters
        self.convolutions = nn.Sequential(*blocks)
        self.head = nn.Linear(filters, 1)

    def forward(self, x):                                   # x: (batch, window, channels)
        z = self.convolutions(x.transpose(1, 2))            # Conv1d wants (batch, channels, time)
        return self.head(z[:, :, -1]).squeeze(-1)           # use only the last time step = target time t


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def receptive_field(config):
    return 1 + config["depth"] * (config["kernel"] - 1)


BASE_CONFIG = {k: HP[k] for k in ["window", "kernel", "depth", "filters", "dropout"]}
print(CNNRegressor(filters=BASE_CONFIG["filters"], kernel=BASE_CONFIG["kernel"], depth=BASE_CONFIG["depth"]))
print("trainable parameters:", count_parameters(CNNRegressor(**{k: BASE_CONFIG[k] for k in ["filters", "kernel", "depth"]})),
      "| receptive field:", receptive_field(BASE_CONFIG), "time steps")

# %% [markdown]
# ## 4.1 Training
#
# - **Standardization** of every input channel and of the target with the mean and standard deviation of the
#   **training packs only** (the validation and test packs must not influence the preprocessing, otherwise information
#   leaks).
# - **Loss:** mean squared error (MSE) on the standardized cell-mean voltage. **Optimizer:** Adam with start learning
#   rate `HP["lr"]` and mini-batches of `HP["batch_size"]` samples.
# - **Learning-rate schedule (`ReduceLROnPlateau`):** if the validation loss has not improved for `HP["lr_patience"]`
#   epochs, the learning rate is multiplied by `HP["lr_factor"]`. Our first run (fixed learning rate, at most 25
#   epochs) had jumpy learning curves and was still improving at the last epoch; more epochs and smaller steps late in
#   training should help with both.
# - **Early stopping** as in 09a: after every epoch we compute the loss on the validation packs. If it has not improved
#   for `HP["patience"]` epochs (at most `HP["max_epochs"]`), we stop and restore the weights of the best epoch. This
#   prevents overfitting without having to guess the number of epochs.
# - Besides the MSE we also store the **RMSE in mV** per epoch: the same information, but in a unit we can compare with
#   the anomaly (40–90 mV). This is our counterpart of the "accuracy" curve of a classifier.
# - Seeds for numpy, random and torch are fixed, so a run is reproducible (on the same hardware).

# %%
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_cnn(config, Xr_tr, yr_tr, Xr_va, yr_va, seed=SEED, hp=HP, verbose=False):
    # Xr_*: (n, window, 3) input windows, yr_*: (n,) cell-mean voltage in mV
    set_seed(seed)
    # ---- standardize every channel and the target with TRAINING statistics only ----
    norm = {"x_mean": Xr_tr.reshape(-1, 3).mean(0), "x_std": Xr_tr.reshape(-1, 3).std(0),
            "y_mean": yr_tr.mean(), "y_std": yr_tr.std()}
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    Xt, yt = to_t((Xr_tr - norm["x_mean"]) / norm["x_std"]), to_t((yr_tr - norm["y_mean"]) / norm["y_std"])
    Xv, yv = to_t((Xr_va - norm["x_mean"]) / norm["x_std"]), to_t((yr_va - norm["y_mean"]) / norm["y_std"])
    # ---- model and training loop with early stopping (as in 09a) ----
    model = CNNRegressor(filters=config["filters"], kernel=config["kernel"], depth=config["depth"],
                         dropout=config["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=hp["lr_factor"], patience=hp["lr_patience"])
    batch_size = hp["batch_size"]
    history = {"train": [], "val": [], "train_rmse_mV": [], "val_rmse_mV": [], "lr": []}
    best_loss, best_state, bad_epochs = np.inf, None, 0
    for epoch in range(hp["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = ((model(Xt[b]) - yt[b]) ** 2).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = np.mean([((model(Xt[i:i + 4096]) - yt[i:i + 4096]) ** 2).mean().item()
                                  for i in range(0, len(Xt), 4096)])
            val_loss = ((model(Xv) - yv) ** 2).mean().item()
        history["train"].append(train_loss); history["val"].append(val_loss)
        history["train_rmse_mV"].append(np.sqrt(train_loss) * norm["y_std"])     # back to mV
        history["val_rmse_mV"].append(np.sqrt(val_loss) * norm["y_std"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if verbose:
            print(f"epoch {epoch:2d}  train MSE {train_loss:.4f}  val MSE {val_loss:.4f}"
                  f"  val RMSE {history['val_rmse_mV'][-1]:5.1f} mV  lr {history['lr'][-1]:.0e}")
        scheduler.step(val_loss)                                       # reduce the learning rate on a plateau
        if val_loss < best_loss:                                       # keep the best weights
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= hp["patience"]:                                  # stop when validation stops improving
                break
    model.load_state_dict(best_state)
    return {"model": model, "norm": norm, "history": history, "config": config}


def cnn_predict(out, I, packs):
    # predicted voltage in mV for every cycle (also early-stop cycles), shape (len(packs), cycles, steps - T_START)
    L, norm, model = out["config"]["window"], out["norm"], out["model"]
    X = cnn_inputs(I, packs, L)
    shape = X.shape[:3]
    X = torch.tensor((X.reshape(-1, L, 3) - norm["x_mean"]) / norm["x_std"], dtype=torch.float32, device=DEVICE)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + 8192]) for i in range(0, len(X), 8192)]).cpu().numpy()
    return (pred * norm["y_std"] + norm["y_mean"]).reshape(shape)


def rmse(R, mask=None):
    # root mean squared residual in mV; mask (packs, cycles) selects cycles (e.g. without early stop)
    R = R if mask is None else R[mask]
    return float(np.sqrt(np.mean(R ** 2)))

# %%
# ===== SET HERE: training =====
# Look at the learning curves in the plot below: if they jump a lot, try a smaller learning rate;
# if the best epoch is close to max_epochs, allow more epochs.
HP["lr"] = 1e-3          # start learning rate of Adam
HP["batch_size"] = 512   # samples per mini-batch
HP["max_epochs"] = 60    # upper limit for the number of epochs
HP["patience"] = 8       # early stopping: stop after this many epochs without improvement on validation
HP["lr_factor"] = 0.5    # learning rate is multiplied by this factor ...
HP["lr_patience"] = 3    # ... after this many epochs without improvement (ReduceLROnPlateau)

# %%
t0 = time.time()
cnn_out = train_cnn(BASE_CONFIG, Xr_train, yr_train, Xr_val, yr_val, verbose=True)
print(f"training time {time.time() - t0:.0f} s")

# predictions for every pack and cycle, and the residual of every cell (measured - predicted), in mV
Y_test = cell_targets(V_test, test_packs)
Vhat_train = cnn_predict(cnn_out, I_trv, train_packs)
Vhat_val = cnn_predict(cnn_out, I_trv, val_packs)
Vhat_test = cnn_predict(cnn_out, I_test, test_packs)
R_train = Y_train - Vhat_train[..., None]                 # (packs, cycles, steps, cells)
R_val = Y_val - Vhat_val[..., None]
R_test = Y_test - Vhat_test[..., None]

ok_train, ok_val = ~early_stop_mask(I_trv, train_packs), ~early_stop_mask(I_trv, val_packs)
print(f"RMSE of the cell residuals (cycles without early stop): "
      f"training packs {rmse(R_train, ok_train):.1f} mV, validation packs {rmse(R_val, ok_val):.1f} mV")

# %% [markdown]
# ## Key plot: learning curves and prediction
#
# **Why this plot?** Before we use the residual as an anomaly score we must trust the model on healthy data.
# - **(a)** Learning curves: does the training converge? Are training and validation loss close (no overfitting)? Where
#   did early stopping stop? The grey steps show when the learning rate was reduced.
# - **(b)** Predicted vs. measured cell-mean voltage on the validation packs (never used for the weights). Points on the
#   diagonal = perfect prediction. Where are the largest errors?
# - **(c), (d)** One late cycle (90): the 10 measured cells and the CNN prediction (black dashed), for a healthy
#   validation pack and for an abnormal test pack. The cell with the most negative mean residual is red. The model is
#   the same in both panels; it never saw an abnormal pack.

# %%
EXAMPLE_CYCLE = 90
t_axis = np.arange(T_START, n_steps)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (a) learning curves
ax = axes[0, 0]
ax.plot(cnn_out["history"]["train"], "o-", ms=3, label="training packs")
ax.plot(cnn_out["history"]["val"], "o-", ms=3, label="validation packs (early stopping)")
best_epoch = int(np.argmin(cnn_out["history"]["val"]))
ax.axvline(best_epoch, color="grey", ls=":", label=f"best epoch {best_epoch}")
ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (standardized target)")
for e in np.where(np.diff(cnn_out["history"]["lr"]) < 0)[0]:
    ax.axvline(e + 1, color="grey", lw=0.6, alpha=0.6)                # learning rate reduced after this epoch
ax.set_title("(a) Learning curves (thin grey lines: learning rate halved)"); ax.legend(fontsize=8)

# (b) predicted vs measured, validation packs, coloured by cycle
ax = axes[0, 1]
meas = Y_val.mean(axis=3)[ok_val].reshape(-1)
pred = Vhat_val[ok_val].reshape(-1)
cyc = np.broadcast_to(np.arange(n_cycles)[None, :, None], Vhat_val.shape)[ok_val].reshape(-1)
rng = np.random.default_rng(SEED)
idx = rng.choice(len(meas), min(20000, len(meas)), replace=False)
sc = ax.scatter(meas[idx], pred[idx], c=cyc[idx], s=2, cmap="viridis", alpha=0.5)
lims = [meas.min() - 20, meas.max() + 20]
ax.plot(lims, lims, "k-", lw=0.8, label="perfect prediction")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Measured cell-mean voltage [mV]"); ax.set_ylabel("Predicted voltage [mV]")
ax.set_title(f"(b) Validation packs: RMSE {np.sqrt(np.mean((meas - pred) ** 2)):.1f} mV")
ax.legend(fontsize=8, loc="upper left")
plt.colorbar(sc, ax=ax, label="Cycle")

# (c), (d) one late cycle: measured cells vs CNN prediction
abnormal_pack = int(np.where(y_test == 1)[0][0])
for ax, (Y, Vh, p_idx, name, letter) in zip(
        [axes[1, 0], axes[1, 1]],
        [(Y_val, Vhat_val, 0, names_trv[val_packs[0]], "c"),
         (Y_test, Vhat_test, abnormal_pack, names_test[abnormal_pack], "d")]):
    m = Y[p_idx, EXAMPLE_CYCLE]                                              # (steps, cells)
    worst = int(np.argmin((m - Vh[p_idx, EXAMPLE_CYCLE][:, None]).mean(axis=0)))
    for c in range(n_cells):
        if c != worst:
            ax.plot(t_axis, m[:, c], color="tab:blue", lw=0.8, alpha=0.5)
    ax.plot(t_axis, m[:, worst], color="tab:red", lw=1.5, label=f"cell {worst} (most negative residual)")
    ax.plot(t_axis, Vh[p_idx, EXAMPLE_CYCLE], "k--", lw=1.5, label="CNN prediction")
    ax.set_xlabel("Time step"); ax.set_ylabel("Cell voltage [mV]")
    ax.set_title(f"({letter}) {name}, cycle {EXAMPLE_CYCLE}")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Think
# - (a): Is there a gap between training and validation loss? Did early stopping stop at the minimum, or would more
#   epochs help?
# - (b): Is the error the same for all voltages and all cycles (colours)? Where is the prediction worst, and why could
#   that be (start of the cycle, end of discharge, steep part of the OCV curve)?
# - (c), (d): Is the remaining error of the model small compared with the anomaly (40–90 mV in late cycles)? Does the
#   prediction follow the healthy (blue) cells in the abnormal pack, so that the red cell stands out?
# - Remember L9: a *better prediction* is not automatically a *better detector*. We will choose the final
#   configuration by detection quality, not by RMSE.

# %% [markdown]
# ## 4.3 Does dropout help? Training with and without dropout
#
# **Dropout (L9).** During training, every output of a convolution is set to 0 with probability $p$, and a different
# random subset in every mini-batch. The network cannot rely on single filters and has to learn redundant features.
# This acts as regularisation against **overfitting**: the typical sign of overfitting is that the training loss keeps
# falling while the validation loss stops falling or rises again (the gap between the curves grows).
# At prediction time dropout is switched off (`model.eval()`).
#
# **Experiment:** we train the same CNN twice, all other hyperparameters equal, same seed:
# once with `dropout = 0` and once with `dropout = HP["dropout_compare"]`. Only one thing changes (09b: one change at a
# time). Note: we measure the training loss in evaluation mode (dropout off), so both curves are comparable.
#
# ## Key plot: learning curves with and without dropout
#
# Left: RMSE in mV per epoch (our counterpart of the accuracy curve; lower is better). Right: MSE loss
# (standardized target). Top: without dropout, bottom: with dropout.

# %%
# ===== SET HERE: dropout value to compare with "no dropout" =====
HP["dropout_compare"] = 0.2

dropout_runs = {}
for p in [0.0, HP["dropout_compare"]]:
    config = dict(BASE_CONFIG, dropout=p)
    t0 = time.time()
    dropout_runs[p] = train_cnn(config, Xr_train, yr_train, Xr_val, yr_val)
    h = dropout_runs[p]["history"]
    best = int(np.argmin(h["val"]))
    print(f"dropout {p:.1f}: {len(h['val'])} epochs, best epoch {best}, "
          f"train RMSE {h['train_rmse_mV'][best]:.1f} mV, val RMSE {h['val_rmse_mV'][best]:.1f} mV "
          f"({time.time() - t0:.0f} s)")

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for row, (p, out) in enumerate(dropout_runs.items()):
    h = out["history"]
    best = int(np.argmin(h["val"]))
    for col, (key_tr, key_va, ylabel, title) in enumerate([
            ("train_rmse_mV", "val_rmse_mV", "RMSE [mV]", "model error (RMSE)"),
            ("train", "val", "MSE (standardized target)", "model loss")]):
        ax = axes[row, col]
        ax.plot(h[key_tr], "-.", label="train")
        ax.plot(h[key_va], "-", label="valid")
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{'Without' if p == 0 else 'With'} dropout (p = {p}): {title}", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
axes[1, 0].set_xlabel("Epoch"); axes[1, 1].set_xlabel("Epoch")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Think
# - Without dropout: does the gap between train and valid grow over the epochs (overfitting), as on the lecture slide?
# - With dropout: is the validation error lower, the same, or higher? Did the training need more epochs?
# - Our model has only a few thousand parameters and 60 000 training samples. Is overfitting likely at all? What is
#   the larger risk for our anomaly detector: a model that is too flexible, or one that is not flexible enough?
# - We keep the dropout value that gives the lower validation error; the final choice is made together with the other
#   hyperparameters by detection quality.

# %% [markdown]
# # 5. From the residual to an anomaly score
#
# The CNN gives the voltage of a typical healthy cell. For every cell $c$ we have the residual
# $r_c(t) = V_c(t) - \hat V(t)$. We turn it into one number per cell and cycle, and one number per pack and cycle:
#
# - **One-sided:** a cell with too high resistance is *below* the prediction. A cell above the prediction is not
#   suspicious for our question, so we keep only $\max(0, -r_c(t))$.
# - **Cell score** = mean of $\max(0, -r_c(t))$ over the 79 time steps of the cycle, in mV (as the per-cycle averaging
#   of the N-CMAPSS notebooks 07a/07b).
# - **Pack score** = the worst cell of the pack (maximum over the 10 cells). The index of that cell is our answer to
#   question 3 (which cell?). Because every cell gets the same treatment, the score does not depend on the cell
#   position.
# - **Cycles that stop early** get score 0 (no alarm), as in Model 1: the current drops to 0 A, the prediction there
#   is not meaningful.
# - **Threshold (first look)** = the highest pack score of the 2 **healthy validation packs** of this fold. The final
#   threshold (section 7) uses the held-out scores of all 10 training packs. The test packs are not used.
# - **First alarm** = the first cycle in which the pack score is above the threshold.

# %%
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

# %% [markdown]
# ## Key plot: pack score over the 100 cycles
#
# **Why this plot?** This is the plot that answers questions 1 and 2. For every pack we draw the pack score per cycle:
# healthy validation packs (grey), normal test packs (blue), abnormal test packs (red), and the threshold (black dashed).
# A good detector keeps the grey and blue curves below the threshold and lifts the red curves above it, as early as
# possible. Cycles with an early stop have score 0 (no alarm).

# %%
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

# %% [markdown]
# ## Think
# - From which cycle on are the red curves clearly above the blue and grey ones? Is that earlier or later than in the
#   raw voltage plot of step 1?
# - Do normal test packs cross the threshold? In which cycles?
# - Compare the grey (healthy validation) and blue (normal test) curves: are they on the same level? If not, the
#   normal test packs are not exactly like the training packs (a small domain shift, L10). What does this mean for a
#   threshold that is set on the validation packs?
# - The threshold comes from only 2 validation packs (200 cycles). How stable is the maximum of 200 values?
# - The healthy scores grow with the cycle number. What does one threshold for all cycles mean for young cycles?
# - Is the localization right (cell 0 in the abnormal packs)? Remember the model never knew the cell index.

# %% [markdown]
# # 6. Choosing the hyperparameters without touching the test packs
#
# **Problem.** We want to choose window, kernel, depth and filters by *detection* quality (L9: a better
# RMSE is not automatically a better detector). But all train_val packs are healthy, and the test packs must stay
# untouched until the end, otherwise our results are optimistic (data leakage).
#
# **Solution from L12 (physics-informed augmentation).** We build an artificial fault into one random cell of each
# validation pack, based on the equivalent-circuit model $V = \mathrm{OCV} - I \cdot R$. A faster-aging cell has an
# extra resistance $\Delta R$ that grows over the cycles:
#
# $$V_\text{fault}(t) = V(t) - \Delta R(\text{cycle}) \cdot I(t-1), \qquad \Delta R(\text{cycle}) = \Delta R_\text{max} \cdot \frac{\text{cycle}}{99}$$
#
# ($I(t-1)$ because the voltage reacts one time step after the current, plot 2(d).) The fault only changes the
# *measured* voltage, the CNN prediction stays the same.
#
# **Metrics** on the 2 clean (label 0) and the same 2 faulty validation packs (label 1), for every fold:
# - **AP** (average precision) over all pack-cycles, threshold-free, as in 07a/09a. The fault grows from 0, so early
#   faulty cycles cannot be detected and AP < 1 even for a perfect method; a random score gives AP ≈ 0.5.
# - **First alarm** of the faulty packs with the threshold = highest score of the clean packs (100 = never).
#
# **Protocol (as in 09b).** 5-fold CV over the 10 train_val packs. We change **one** design choice per experiment.
# After each experiment we **read the best value from the plot and enter it by hand** in the cell marked
# "ENTER BY HAND"; the next experiment uses it. The candidate values are set at the top of each experiment cell.
# Dropout was already tested in 4.3 and stays at 0.
#
# **How to read the plots.** Top: mean AP ± std over the 5 folds (higher is better). Bottom: mean first alarm of the
# synthetic fault (earlier is better). If two values are within each other's error bars, the difference is not
# reliable; then we take the simpler (smaller, faster) model.
#
# *Runtime:* every candidate = 5 trainings (one per fold), about 2 minutes on a CPU, less on a Colab GPU. Results are
# kept in a cache, so a configuration is never trained twice.

# %%
# ===== SET HERE: size of the synthetic fault =====
HP["delta_r_max"] = 0.020    # extra resistance of the faulty cell in the last cycle, in Ohm (20 mOhm)

# %%
from sklearn.metrics import average_precision_score


def inject_fault(V, I, packs, fault_cells, delta_r_max=None):
    # copy of V[packs] where cell fault_cells[i] of pack i gets a growing extra resistance
    delta_r_max = HP["delta_r_max"] if delta_r_max is None else delta_r_max
    Vf = V[packs].copy()
    I_prev = np.concatenate([np.zeros_like(I[packs][:, :, :1]), I[packs][:, :, :-1]], axis=2)   # I(t-1)
    delta_r = delta_r_max * np.arange(V.shape[1]) / (V.shape[1] - 1)                          # per cycle
    for i, cell in enumerate(fault_cells):
        Vf[i, :, :, cell] -= delta_r[:, None] * I_prev[i]
    return Vf


def evaluate(c, f):
    # c, f: pack scores (packs, cycles) of the clean and faulty validation packs. Returns AP and mean first alarm
    ap = average_precision_score(np.r_[np.zeros(c.size), np.ones(f.size)], np.r_[c.ravel(), f.ravel()])
    thr = c.max()
    alarms = [first_alarm(s, thr) for s in f]
    return {"AP": ap, "first_alarm": np.mean([n_cycles if a is None else a for a in alarms])}


def train_fold(config, fold, seed=SEED):
    # train on the 8 training packs of a fold, return the model and the clean / faulty validation pack scores
    tr, va = folds[fold]
    L = config["window"]
    Xr_tr, yr_tr = training_rows(cnn_inputs(I_trv, tr, L), cell_targets(V_trv, tr), I_trv, tr)
    Xr_va, yr_va = training_rows(cnn_inputs(I_trv, va, L), cell_targets(V_trv, va), I_trv, va)
    out = train_cnn(config, Xr_tr, yr_tr, Xr_va, yr_va, seed=seed)
    vhat = cnn_predict(out, I_trv, va)[..., None]
    fault_cells = np.random.default_rng(SEED + fold).integers(0, n_cells, size=len(va))
    V_f = inject_fault(V_trv, I_trv, va, fault_cells)
    cut = early_stop_mask(I_trv, va)
    clean, _ = pack_scores(cell_scores(cell_targets(V_trv, va) - vhat), cut)
    faulty, _ = pack_scores(cell_scores(V_f[:, :, T_START:, :] * 1000.0 - vhat), cut)
    return {"model_out": out, "val_packs": va, "clean": clean, "faulty": faulty, **evaluate(clean, faulty)}


def mean_std(results, key):
    v = np.array([r[key] for r in results])
    return v.mean(), v.std()

# %%
cache = {}                            # configuration -> results of the 5 folds


def run_candidates(configs):
    # configs: {label: config}. Trains every configuration on the 5 folds (or takes it from the cache).
    out, t0 = {}, time.time()
    for label, cfg in configs.items():
        key = tuple(sorted(cfg.items()))
        if key not in cache:
            cache[key] = [train_fold(cfg, f) for f in range(N_FOLDS)]
        out[label] = cache[key]
        ap, fa = mean_std(out[label], "AP"), mean_std(out[label], "first_alarm")
        print(f"{label:<14s} AP {ap[0]:.3f} ± {ap[1]:.3f}   first alarm {fa[0]:5.1f} ± {fa[1]:4.1f}   ({time.time() - t0:.0f} s)")
    return out


def plot_experiment(results, title):
    # results: {label: list of fold results with keys "AP" and "first_alarm"}
    labels = list(results)
    ap = [mean_std(results[l], "AP") for l in labels]
    fa = [mean_std(results[l], "first_alarm") for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, vals, ylabel in [(axes[0], ap, "AP (synthetic fault), higher = better"),
                             (axes[1], fa, "First alarm cycle, lower = better")]:
        ax.errorbar(labels, [v[0] for v in vals], yerr=[v[1] for v in vals], marker="o", capsize=4, color="tab:blue")
        for x, v in enumerate(vals):
            ax.annotate(f"{v[0]:.3f}" if vals is ap else f"{v[0]:.1f}", (x, v[0]), textcoords="offset points",
                        xytext=(8, 4), fontsize=9)
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.15)
    fig.suptitle(f"{title} (mean ± std over 5 folds)")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 6.1 Experiment 1: window length $L$
#
# How much current history does the CNN need? All other settings as in section 4
# (kernel size $k$, depth $d$, filters of section 4).

# %%
CANDIDATES = [5, 10, 20, 40]         # <- SET HERE: window lengths to compare
exp_window = run_candidates({f"L = {L}": dict(BASE_CONFIG, window=L, dropout=0.0) for L in CANDIDATES})
plot_experiment(exp_window, "Experiment 1: window length")

# %% [markdown]
# **Read the plot:** which window has the highest AP? Is the difference larger than the error bars? A window longer
# than the receptive field (here $1 + 3 \cdot 4 = 13$) cannot help, the oldest positions are never used.

# %%
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10

# %% [markdown]
# ## 6.2 Experiment 2: kernel size $k$ × depth $d$
#
# Together they set the receptive field $R = 1 + d\,(k-1)$ (L9): (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.
# The window is the one chosen in experiment 1.

# %%
CANDIDATES = [(3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size k, depth d) to compare
exp_kl = run_candidates({f"k={k}, d={d}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, depth=d, dropout=0.0)
                         for k, d in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size k x depth d")

# %% [markdown]
# **Read the plot:** does a larger receptive field help detection? Compare it with the chosen window: if the receptive
# field is longer than the window, the extra reach only sees the "at rest" padding.

# %% [markdown]
# **Our decision: k = 5, d = 3.** The AP of (5, 3) and (5, 5) is the same within the error bars, but (5, 3) gives
# the earlier first alarm and trains about 4 times faster. Its receptive field ($1 + 3 \cdot 4 = 13$) already covers
# the whole window of 10 steps; with d = 5 (receptive field 21) the extra reach only sees padding. So we take the
# simpler model (rule from 09b: if two values are within the error bars, take the simpler one).

# %%
# ===== ENTER BY HAND: best kernel size k and depth d from the plot above =====
CHOSEN_KERNEL, CHOSEN_DEPTH = 5, 3

# %% [markdown]
# ## 6.3 Experiment 3: number of filters
#
# More filters = more patterns the CNN can learn (capacity), but also more parameters.

# %%
CANDIDATES = [8, 16, 32]             # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   depth=CHOSEN_DEPTH, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")

# %% [markdown]
# **Read the plot:** does the larger model detect better, or only predict better (L9)? If the AP values overlap, the
# smaller model is the safer choice, unless another number clearly differs.
#
# **Our decision: 16 filters.** The AP of 16 and 32 filters is the same within the error bars, so we take the simpler
# model (rule from 09b), which also trains about 3-4 times faster. 32 filters would give a more stable first alarm over the
# folds (smaller error bar), which we mention as a trade-off in the discussion.

# %%
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 16

# %%
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
print("final configuration:", FINAL_CONFIG, "| receptive field:", receptive_field(FINAL_CONFIG))

# %% [markdown]
# ## 6.4 Accepted design changes, step by step
#
# One plot for the slides (style of L10): the result after every accepted change, from the start configuration of section
# 4 to the final CNN. All points come from the cache, nothing is trained again.
#
# The last point (right of the red line) does not change the CNN but the **threshold**: instead of one k from the clean
# validation packs, a k per age (maximum in the sliding window of cycles $n-5 \dots n+4$, as in section 7). AP does not
# depend on any threshold, so it only appears in the first-alarm panel.

# %%
steps = {"start\n(section 4)": BASE_CONFIG,
         f"window {CHOSEN_WINDOW}": dict(BASE_CONFIG, window=CHOSEN_WINDOW),
         f"k = {CHOSEN_KERNEL},\nd = {CHOSEN_DEPTH}": dict(BASE_CONFIG, window=CHOSEN_WINDOW,
                                                                  kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH),
         f"{CHOSEN_FILTERS} filters": FINAL_CONFIG}
step_results = run_candidates(steps)                                     # all from the cache


def first_alarm_per_age(r, half=5):
    # first alarm of the faulty validation packs with a threshold per cycle from the clean validation packs
    thr = np.array([r["clean"][:, max(0, n - half):n + half].max() for n in range(n_cycles)])
    alarms = [first_alarm(s, thr) for s in r["faulty"]]
    return np.mean([n_cycles if a is None else a for a in alarms])


per_age = np.array([first_alarm_per_age(r) for r in final_results])
print(f"per-age threshold: first alarm {per_age.mean():.1f} ± {per_age.std():.1f}")

labels = list(steps)
ap = np.array([mean_std(step_results[l], "AP") for l in labels])
fa = np.array([mean_std(step_results[l], "first_alarm") for l in labels] + [(per_age.mean(), per_age.std())])
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, vals, xl, ylabel in [(axes[0], ap, labels, "AP (synthetic fault), higher = better"),
                             (axes[1], fa, labels + ["threshold\nper age"], "First alarm cycle, lower = better")]:
    ax.errorbar(xl, vals[:, 0], yerr=vals[:, 1], marker="o", capsize=4, color="tab:blue")
    for x, v in enumerate(vals):
        ax.annotate(f"{v[0]:.3f}" if vals is ap else f"{v[0]:.1f}", (x, v[0]), textcoords="offset points",
                    xytext=(8, 4), fontsize=9)
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.12)
axes[1].axvline(len(labels) - 0.5, color="red", ls="--")
axes[1].text(len(labels) - 0.45, fa[:, 0].max(), "threshold", color="red", fontsize=9, va="top")
fig.suptitle("Accepted CNN design changes (mean ± std over 5 folds)")
plt.tight_layout(); save(fig, "step6_design_changes"); plt.show()

# %% [markdown]
# **Read the plot:** the architecture changes move AP and first alarm only within the error bars. The big step comes from
# the per-age threshold. This is the main message of Model 3: a good model of the healthy cell is needed, but *when* we
# alarm is decided by how the threshold follows the aging.
#
# ## 6.5 Robustness over seeds
#
# The lecturer's point in L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (the
# seed changes the start weights and the batch order; folds and synthetic fault stay the same) and show every seed.

# %%
SEEDS = [7, 42, 123]                 # <- SET HERE: seeds to compare (42 = SEED is already in the cache)
seed_results = {s: final_results if s == SEED else [train_fold(FINAL_CONFIG, f, seed=s) for f in range(N_FOLDS)]
                for s in SEEDS}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, key, ylabel in [(axes[0], "AP", "AP (synthetic fault)"), (axes[1], "first_alarm", "First alarm cycle")]:
    per_seed = np.array([mean_std(seed_results[s], key)[0] for s in SEEDS])
    for i, s in enumerate(SEEDS):
        ax.plot(i, per_seed[i], "o", ms=8, label=f"seed {s}")
    ax.errorbar(len(SEEDS), per_seed.mean(), yerr=per_seed.std(), fmt="o", color="k", capsize=5, label="mean ± SD")
    ax.set_xticks(range(len(SEEDS) + 1), [f"seed {s}" for s in SEEDS] + ["mean"])
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
    print(f"{key:12s}", "  ".join(f"seed {s}: {v:.3f}" for s, v in zip(SEEDS, per_seed)),
          f"| mean {per_seed.mean():.3f} ± {per_seed.std():.3f}")
fig.suptitle(f"Final CNN over {len(SEEDS)} seeds (each point: mean over 5 folds)")
plt.tight_layout(); save(fig, "step6_seeds"); plt.show()

# %% [markdown]
# **Read the plot:** if the seeds lie close together compared with the differences between the candidates in 6.1-6.3,
# the choices above do not depend on luck with the start weights.
#
# ## Think
# - Which design choice changed the result most? Was any difference larger than the error bars?
# - Limitation: $\Delta R_\text{max}$ = 20 mΩ was chosen so that the size is similar to the real anomaly seen in the
#   exploration, which uses a little knowledge of the test data. The real fault also has a capacity effect that the
#   synthetic one does not have.

# %% [markdown]
# # 7. Final threshold, frozen before testing
#
# We use the same frame as Model 0 and Model 1:
# - **Held-out scores of all 10 training packs.** Each of the 5 folds scores its 2 validation packs with a CNN that never
#   saw them, so after 5 folds every training pack has an honest healthy score per cycle.
# - **Two threshold variants** (as in Model 1):
#   - *one k*: the highest held-out score of all cycles, times a margin;
#   - *per age*: $k(n)$ = the highest held-out score in the sliding window of cycles $n-5 \dots n+4$, times a margin.
#     Healthy scores grow with age, so young cycles get a lower threshold.
# - **Margin** against the noise of a maximum of only a few values (Model 1 per age had 3 false-alarm packs without it).
# - **Normalized score** = score / k, so an alarm is always "normalized score > 1" and the evaluation functions of
#   Model 0/1 can be used unchanged.
# - **Test score** = mean of the 5 fold CNNs (one score per pack and cycle, the same format as Model 0/1).

# %%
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

# %% [markdown]
# ## Choosing the margin: an honest false-alarm rate
#
# How many false alarms would a new healthy pack get? We check it with the held-out scores (leave one pack out): the
# threshold is computed from 9 packs and applied to the 10th, for every pack in turn and for several margins.
#
# ## Key plot: false alarms vs. margin

# %%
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

# %% [markdown]
# **Read the plot:** for each variant take the smallest margin at which its curve is clearly below 1 %. A larger margin
# means fewer false alarms but later alarms. The two variants may get different margins (margin 1.0 = no margin).

# %%
# ===== ENTER BY HAND: one margin per variant from the plot above =====
MARGIN_ONE = 1.0      # one k:   already at 1.0 clearly below 1 %
MARGIN_AGE = 1.2      # per age: 1.0 is above 1 %, 1.2 clearly below

k_one = MARGIN_ONE * thresholds(cv_scores, per_age=False)
k_age = MARGIN_AGE * thresholds(cv_scores, per_age=True)

# %% [markdown]
# ## Key plot: held-out healthy scores and the two thresholds
#
# **Why this plot?** It shows what the threshold is made of: the held-out scores of the 10 healthy training packs
# (grey), the threshold "one k" and the threshold "per age". Where is the per-age threshold much lower than one k?

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cycles, cv_scores.T, color=GREY, lw=0.7, alpha=0.7)
ax.plot(cycles, k_one, color=DARK, ls="--", label=f"one k (margin {MARGIN_ONE})")
ax.plot(cycles, k_age, color=TEAL, lw=2, label=f"per age (margin {MARGIN_AGE})")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score [mV]"); ax.legend()
plt.tight_layout(); save(fig, "step7_thresholds"); plt.show()

# %% [markdown]
# # 8. Test: evaluation as in Model 0 and Model 1
#
# Only now are the test packs used, once. The functions below are copied unchanged from the Model 0/1 notebooks:
# confusion matrix per pack (a pack is flagged if any cycle is above k), first alarm per abnormal pack, and the AMOC
# curve (mean first-alarm cycle vs. % of normal test cycles above k).

# %%
# test score: mean of the 5 fold CNNs, early-stop cycles = 0
cut_test = early_stop_mask(I_test, test_packs)
test_raw = np.mean([pack_scores(cell_scores(Y_test - cnn_predict(r["model_out"], I_test, test_packs)[..., None]),
                                cut_test)[0] for r in final_results], axis=0)
test_scores = {"CNN, one k": test_raw / k_one[None, :],          # normalized: alarm if > 1
               "CNN, per age": test_raw / k_age[None, :]}

# %%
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

# %%
rows = []
for name, s in test_scores.items():
    TP, TN, FP, FN = calculate_confusion_matrix(y_test, s.max(axis=1) > 1)
    rows.append({"model": name, "TP": TP, "FN": FN, "FP": FP, "TN": TN,
                 "first alarm (abnormal packs)": list(first_alarms(s[y_test == 1], 1)),
                 **{k: v for k, v in amoc_summary(s, y_test, 1).items() if k != "k"}})
results = pd.DataFrame(rows)
results.round(1)

# %% [markdown]
# ## Key plot: test scores against the two thresholds, and AMOC curve
#
# - **(a)** The same plot as in section 7, now with the 10 test packs (score in mV). The thresholds are the ones frozen in
#   section 7, unchanged. A pack gets its first alarm where its curve first crosses the line. This shows why one k alarms
#   so late: the abnormal packs cross the per-age line early, but the one-k line only late or never.
# - **(b)** AMOC: for every possible threshold, the share of normal test cycles above it (x) and the mean first alarm of
#   the abnormal packs (y). Lower left is better. The dot is our operating point (k from the training packs).

# %%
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

# %% [markdown]
# ## Summary figure for the slides: ROC/PRC vs. AMOC
#
# Same layout as the Model 0 slide. Left: why ROC and PRC cannot rank our variants (per pack every variant is perfect;
# per cycle the labels are wrong, because we do not know from which cycle a pack is abnormal). Right: the AMOC curve,
# which measures what we care about: how early, at which false-alarm rate.

# %%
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

# %% [markdown]
# **Read it like the Model 0 slide:** per pack every variant gets AUROC = 1, so ROC cannot rank them. The AMOC curve
# shows the difference: lower left is better; the dot is where we really operate (k from the training packs).

# %% [markdown]
# ## Export for the group comparison

# %%
os.makedirs("results", exist_ok=True)
np.savez("results/scores_model3_CNN.npz", test_raw=test_raw, k_one=k_one, k_age=k_age, cv_scores=cv_scores,
         test_names=names_test, y_test=y_test, config=str(FINAL_CONFIG), margin_one=MARGIN_ONE, margin_age=MARGIN_AGE)
print("saved results/scores_model3_CNN.npz")

# %% [markdown]
# # 9. Summary and discussion
#
# **Roadmap question of Model 3:** does modelling the load from the current (CNN) beat dividing by it (gap per ampere,
# Model 1)? Compare the AMOC numbers above with Model 1 ("gap per ampere only, per age").
#
# **What to say about the method**
# - All 10 cells of a pack get the same input, so the CNN predicts the same voltage for all of them. Inside a pack the
#   ranking of the cells is therefore the same as the ranking of the raw voltages. What the CNN adds over Model 0/1 is
#   an **absolute** reference: how low a healthy cell may be at this current, charge and age. This also explains why
#   normal test packs score higher than the training packs (small domain shift between packs, L10).
# - The hyperparameters were chosen with a physics-based synthetic fault (L12); its size (20 mΩ) uses a little knowledge
#   of the data, and it models only extra resistance, no capacity loss.
# - The threshold rests on 10 healthy packs only; the margin was chosen with a leave-one-pack-out false-alarm estimate.
# - The test score is the mean of 5 CNNs, the held-out scores come from single CNNs: the mean is a little smoother, so
#   the real false-alarm rate on the test packs can be slightly lower than estimated.
