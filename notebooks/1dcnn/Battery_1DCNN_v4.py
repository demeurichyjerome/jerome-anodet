# Battery_1DCNN: steps 1-3b (complete code). Each "# %%" marks one notebook cell.
# Hyperparameters: see the cell "HP = {...}" near the top.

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
import matplotlib.pyplot as plt

# Fix the random seed so that every run gives the same numbers (important for the presentation).
SEED = 42
np.random.seed(SEED)

plt.rcParams["figure.dpi"] = 110

# %% [markdown]
# ## Hyperparameters: change them here
#
# All settings of the CNN are collected in this one cell, so you never have to search the code. After a change, run the
# notebook again from here (Runtime → Run after). What each value does is explained in the section given in brackets.

# %%
HP = {
    # ---- input (section 3) ----
    "window": 20,          # L: number of past time steps the CNN sees for one prediction
    # ---- network (section 4) ----
    "layers": 3,           # number of causal convolution layers
    "kernel": 5,           # filter length; receptive field = 1 + layers * (kernel - 1)
    "filters": 16,         # number of filters per layer
    "dropout": 0.0,        # dropout after every convolution (0 = off)
    # ---- training (section 4.1) ----
    "lr": 1e-3,            # start learning rate of Adam
    "batch_size": 512,     # samples per mini-batch
    "max_epochs": 60,      # upper limit for the number of epochs
    "patience": 8,         # early stopping: stop after this many epochs without improvement on validation
    "lr_factor": 0.5,      # learning rate is multiplied by this factor ...
    "lr_patience": 3,      # ... after this many epochs without improvement (ReduceLROnPlateau)
    # ---- dropout comparison (section 4.3) ----
    "dropout_compare": 0.2,
}
print("receptive field:", 1 + HP["layers"] * (HP["kernel"] - 1), "time steps | window:", HP["window"])

# %% [markdown]
# # 1. Load the data
#
# The arrays were prepared by the course loader (`Dataset07_Battery_data_Loader.ipynb`) and are stored in our shared
# Google Drive folder. We download the folder with `gdown` (pre-installed in Colab). If the download does not work,
# mount your Drive instead and set `DATA_DIR` by hand (see the comment in the cell).
#
# Files we need (window = 80 time steps):
#
# | file | shape | meaning |
# |---|---|---|
# | `I_<split>.npy` | (packs, cycles, 80) | pack current in A, shared by all cells |
# | `V_<split>.npy` | (packs, cycles, 80, 10) | voltage of each of the 10 cells in V |
# | `meta_<split>.npy` | (packs,) | pack names, they contain the label (`normal` / `abnormal`) |

# %%
DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1szHa6KKKOFW9g2nm0vF89uoHcuAS4Vjt"
LOCAL_DIR = "battery_data"   # the folder is downloaded to here


def find_data_dir(root):
    # Search recursively for the folder that contains I_train_val.npy (works whatever the sub-folder is called).
    hits = glob.glob(os.path.join(root, "**", "I_train_val.npy"), recursive=True)
    return os.path.dirname(hits[0]) if hits else None


DATA_DIR = find_data_dir(LOCAL_DIR)
if DATA_DIR is None:
    import gdown
    gdown.download_folder(DRIVE_FOLDER_URL, output=LOCAL_DIR, quiet=True)
    DATA_DIR = find_data_dir(LOCAL_DIR)

# Fallback if the download fails:
# from google.colab import drive; drive.mount("/content/drive")
# DATA_DIR = "/content/drive/MyDrive/<path to the folder with the .npy files>"

print("Data folder:", DATA_DIR)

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
        ax_v.plot(t, V[n_pack, n_cycle, :, highlight], color="tab:red", lw=1.5, label=f"cell {highlight + 1} (lowest mean)")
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
# **What we do *not* give the CNN:** the cell index (the faulty cell is always cell 1, a shortcut) and the voltages of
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
WINDOW = HP["window"]   # set in the hyperparameter cell at the top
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
# - **Receptive field** of $n$ layers with kernel size $k$ (no dilation): $\mathrm{RF} = 1 + n\,(k-1)$. Inputs older than
#   the receptive field cannot influence the prediction, even if they are in the window.
# - A filter always covers **all three channels**, so it can combine current, charge and age (the interaction
#   current × age).
# - **Head:** a linear layer on the last time step of the last convolution = the prediction for the target time $t$.
#
# **Starting configuration** (hyperparameter cell at the top): 3 layers, kernel 5, 16 filters, no dropout → RF = 13
# time steps. This covers the current
# step and the relaxation after it (plot 2(d)). Window length, kernel, depth and filters are tuned later with
# cross-validation, **one change at a time** (09b).
#
# *Runtime:* one training takes roughly 20–60 s on a Colab CPU; a GPU runtime (Runtime → Change runtime type) is faster.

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
    def __init__(self, n_inputs=3, filters=16, kernel=5, layers=3, dropout=0.0):
        super().__init__()
        blocks, ch = [], n_inputs
        for _ in range(layers):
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
    return 1 + config["layers"] * (config["kernel"] - 1)


# the network settings come from the hyperparameter cell at the top
BASE_CONFIG = {k: HP[k] for k in ["window", "kernel", "layers", "filters", "dropout"]}
print(CNNRegressor(filters=BASE_CONFIG["filters"], kernel=BASE_CONFIG["kernel"], layers=BASE_CONFIG["layers"]))
print("trainable parameters:", count_parameters(CNNRegressor(**{k: BASE_CONFIG[k] for k in ["filters", "kernel", "layers"]})),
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
    model = CNNRegressor(filters=config["filters"], kernel=config["kernel"], layers=config["layers"],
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
    ax.plot(t_axis, m[:, worst], color="tab:red", lw=1.5, label=f"cell {worst + 1} (most negative residual)")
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
