# %% [markdown]
# # Detecting accelerated aging in Li-ion battery packs with a causal 1D-CNN (Model 3)
#
# **Dataset 7.** Each pack has 10 cells in series, 100 discharge cycles, 80 time steps per cycle: one pack current and
# 10 cell voltages. The 10 training packs are all normal; the test set has 5 normal and 5 abnormal packs, where one cell
# ages faster. Labels exist only per pack.
#
# **Approach.** We have no faulty examples for training, so this is **novelty detection** (L5). A causal 1D-CNN (L9)
# learns how the voltage of a healthy cell follows the current. A faster-aging cell drops lower than predicted; this
# **regression residual** (L7) is our anomaly score.
#
# **Questions**
# 1. Can we tell abnormal from normal packs?
# 2. How early (which cycle) is the first alarm, at a fixed false-alarm rate?
# 3. Which cell is responsible?
#
# **Content:** 1 data · 2 what drives the voltage · 3 CNN input · 4 CNN and training · 5 anomaly score ·
# 6 hyperparameters · 7 threshold · 8 test · 9 summary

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
# We load the arrays prepared by the course loader, with the same loading cell as Model 0 and Model 1.
# `I` is the pack current (packs, cycles, 80), `V` the 10 cell voltages (packs, cycles, 80, 10), `meta` the pack names
# with the label.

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
# We check for missing values and plausible ranges (a Li-ion cell stays between about 2.5 and 4.2 V), and count the
# cycles where the tester stops the discharge early (current drops to 0 A). These early-stop cycles need special care
# later.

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
# The CNN will predict the voltage from the current. Before building it we check that this makes sense and which inputs
# it needs.
#
# ## Key plot: one cycle, and voltage vs. current over the whole life of the packs
#
# (a), (b) one late cycle of a normal and an abnormal pack; (c) mean cell voltage vs. current for all training cycles,
# coloured by cycle; (d) correlation between a current step and the voltage change some steps later.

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
# **What we see**
# - The voltage follows every current step. In the abnormal pack one cell (red) drops lower at high current, but the
#   difference is small compared with the load effect, so we need a model of the load.
# - (c) At the same current the voltage spreads widely, ordered by cycle colour: the CNN also needs the **age** and the
#   **state of charge**, not only the current.
# - (d) The voltage reacts exactly **one time step** after a current step (correlation −0.97). The CNN must see the
#   recent past, so it gets a window of current history.

# %% [markdown]
# # 3. Input and target of the regression
#
# The CNN predicts the voltage of a healthy cell at time t from a window of the last L time steps (L7, regression
# residual). Measured minus predicted voltage is the residual; it becomes negative for a cell that ages faster.
#
# ## 3.1 Train / validation split by pack
#
# We split the 10 training packs into 8 for training and 2 for validation, always **by pack** (cycles of one pack are
# too similar, a cycle split would leak). Same folds as the group: `KFold(5, shuffle=True, random_state=42)`. Here we
# use fold 0; all 5 folds come in section 6.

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
# Plot 2(c) showed that the current alone is not enough. At every position of the window the CNN gets:
# - **current I**: the load and its steps;
# - **removed charge Q** (running sum of the current in the cycle): the state of charge;
# - **cycle number**: the age.
#
# The CNN does **not** get the cell index (the faulty cell is always cell 0, a shortcut) or the other cells' voltages.
#
# The window length L starts at 20 and is tuned in section 6. Before the start of a cycle the window is filled with
# "at rest" (I = 0, Q = 0). Early-stop cycles are removed from training, but scored later.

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
# All 10 cells of a pack get the same input, so the CNN can only predict one voltage per time step. Training on all 10
# cells gives the same model as training on their mean voltage, so we use the mean (10× fewer samples). The residual is
# then computed for every cell separately.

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
# (a) One cycle with three example windows (shaded) and their target voltage (red dot). (b)–(d) The three input
# channels inside these windows; position 0 is the target time.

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
# **What we see**
# - Every window ends at the target time: the CNN never sees the future.
# - At t = 5 the window reaches back before the cycle and is filled with "at rest" (current 0).
# - Q separates windows with the same current but a different state of charge; the cycle number is constant inside a
#   window and gives the age.

# %% [markdown]
# # 4. The causal 1D-CNN
#
# **Why a CNN (L9)?** The voltage drop depends on current × resistance × age, and after each step the voltage relaxes.
# A CNN slides the same small filters over the window, so it recognises a current step wherever it happens, with few
# parameters. **Causal** padding: the output at time t uses only inputs up to t. The last layer turns the features at
# time t into one voltage. We use the causal 1D-CNN of notebook 09a.
#
# **Start configuration:** kernel size k = 5, depth d = 3 conv layers, 16 filters, no dropout. The receptive field
# (how far back the CNN can see) is 13 time steps (L9). Window, k, d and filters are tuned in section 6, one change at a
# time (NB 09b).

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
# As in NB 09a: inputs and target standardized with training-pack statistics only; MSE loss; Adam; the learning rate is
# halved when the validation loss stops improving; **early stopping** keeps the weights of the best epoch. We also log
# the RMSE in mV, which we can compare with the size of the anomaly (40–90 mV). Seeds are fixed, so a run is
# reproducible.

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
# (a) Learning curves, (b) predicted vs. measured voltage on the validation packs, (c), (d) one late cycle (90) of a
# healthy validation pack and of an abnormal pack with the CNN prediction.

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
# **What we see**
# - (a) Training and validation loss fall together, no overfitting; early stopping keeps the best epoch.
# - (b) Validation RMSE about 10 mV. The largest errors are at low voltage in late cycles (end of discharge).
# - (c) In the healthy pack all cells stay close to the prediction. (d) In the abnormal pack the CNN follows the healthy
#   cells and cell 0 drops clearly below it, by much more than the model error. That negative residual is our score.
# - A better prediction is not automatically a better detector (L9), so section 6 chooses by detection quality.

# %% [markdown]
# ## 4.3 Does dropout help?
#
# Dropout (L9) switches off random neurons during training and acts against overfitting. We train the same CNN once
# without dropout and once with dropout 0.2, everything else equal (one change at a time, NB 09b).
#
# ## Key plot: learning curves with and without dropout
#
# Top: without, bottom: with dropout. Left: RMSE in mV (our counterpart of the accuracy curve, lower is better).
# Right: MSE loss.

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
# **What we see**
# - Without dropout the validation RMSE reaches about 10 mV, and training and validation stay close: there is hardly any
#   overfitting to prevent (small network, about 60 000 training windows).
# - With dropout both curves lie on top of each other but at about 17 mV, clearly worse.
# - **Decision: no dropout.**

# %% [markdown]
# # 5. From the residual to an anomaly score
#
# We turn the residuals into one number per pack and cycle:
# - **cell score** = mean over the cycle of how far the cell lies **below** the prediction, in mV (one-sided, as in
#   NB 09a; per-cycle averaging as in NB 07a);
# - **pack score** = the worst of the 10 cells; its index answers question 3 (which cell);
# - **early-stop cycles** get score 0 (no alarm), as in Model 1.
#
# Here we only look at the 2 healthy validation packs of fold 0. The test packs stay untouched until section 8.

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
print("pack score of the 2 healthy validation packs [mV]:")
for i, p in enumerate(val_packs):
    print(f"  {names_trv[p]}: median {np.median(score_val[i]):5.2f}, cycles 1-50 max {score_val[i, :50].max():5.2f}, "
          f"cycles 51-100 max {score_val[i, 50:].max():5.2f}")

# %% [markdown]
# ## Key plot: pack score of healthy packs over the 100 cycles
#
# Pack score per cycle of the 2 validation packs (not seen in training), linear and log axis.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, title in [(axes[0], "(a) Pack score per cycle"), (axes[1], "(b) Same, log scale")]:
    for i, p in enumerate(val_packs):
        ax.plot(np.arange(1, n_cycles + 1), score_val[i], lw=1, label=names_trv[p])
    ax.set_xlabel("Cycle"); ax.set_ylabel("Pack score [mV]"); ax.set_title(title); ax.legend(fontsize=8)
axes[1].set_yscale("symlog", linthresh=1)
plt.tight_layout(); save(fig, "step5_pack_scores_val"); plt.show()

# %% [markdown]
# **What we see**
# - Up to cycle 50 the healthy score stays low (below 14 mV); after cycle 70 it becomes noisy with single peaks up to
#   about 38 mV.
# - The two packs lie on different levels (pack 02 around 5–15 mV, pack 09 mostly below 5 mV): healthy packs differ, so
#   two packs are too few for a threshold. Section 7 uses all 10 training packs.
# - A single threshold for all cycles would be set by the old, noisy cycles and be far too high for young cycles. This
#   motivates the **per-age threshold** of section 7.
# - The zeros are early-stop cycles.

# %% [markdown]
# # 6. Choosing the hyperparameters without touching the test packs
#
# **Problem.** We want to choose by detection quality, but all training packs are healthy and the test packs must stay
# untouched.
#
# **Solution (L12, physics-informed augmentation).** In each validation pack we add an extra, slowly growing resistance
# (0 → 20 mΩ over the 100 cycles) to one random cell. This mimics a faster-aging cell.
#
# **Protocol (NB 09b).** 5-fold CV; one design choice per experiment; the best value is read from the plot and
# **entered by hand**. Metrics: **AP** (threshold-free, L9) and the **first alarm** of the faulty packs (threshold =
# highest score of the clean packs). If two values overlap within the error bars, we take the simpler model.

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
# ## 6.1 Experiment 1: window length L

# %%
CANDIDATES = [5, 10, 20, 40]         # <- SET HERE: window lengths to compare
exp_window = run_candidates({f"L = {L}": dict(BASE_CONFIG, window=L, dropout=0.0) for L in CANDIDATES})
plot_experiment(exp_window, "Experiment 1: window length")

# %% [markdown]
# **What we see:** AP is the same for all windows within the error bars (about 0.89–0.90). L = 10 gives the earliest
# first alarm; L = 5 is slightly worse (too short to see the last current step). → **L = 10**.

# %%
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10

# %% [markdown]
# ## 6.2 Experiment 2: kernel size k × depth d
#
# Together they set the receptive field (L9): (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.

# %%
CANDIDATES = [(3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size k, depth d) to compare
exp_kl = run_candidates({f"k={k}, d={d}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, depth=d, dropout=0.0)
                         for k, d in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size k x depth d")

# %% [markdown]
# **What we see:** AP is the same within the error bars. (5, 3) gives the earliest first alarm and trains about 4×
# faster than (5, 5); its receptive field of 13 already covers the window of 10, more reach only sees padding.
# → **k = 5, d = 3**.

# %%
# ===== ENTER BY HAND: best kernel size k and depth d from the plot above =====
CHOSEN_KERNEL, CHOSEN_DEPTH = 5, 3

# %% [markdown]
# ## 6.3 Experiment 3: number of filters

# %%
CANDIDATES = [8, 16, 32]             # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   depth=CHOSEN_DEPTH, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")

# %% [markdown]
# **What we see:** 8 filters are clearly worse. 16 and 32 filters are the same within the error bars; 32 is more stable
# over the folds but slower. → **16 filters** (simpler model, NB 09b).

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
# The result after every accepted change (style of L10), from the start configuration to the final CNN. The last point
# changes the **threshold** instead of the CNN: a threshold per age instead of one for all cycles.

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
# **What we see:** the architecture changes move AP and first alarm only within the error bars. The big step (first
# alarm 63 → 11) comes from the per-age threshold. Section 7 builds this threshold properly.
#
# ## 6.5 Robustness over seeds
#
# L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (other start weights and
# batch order; same folds and synthetic fault).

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
# **What we see:** the 3 seeds lie close together (AP 0.900 ± 0.003, about ten times less spread than over the folds).
# The choices above do not depend on luck with the start weights.
#
# **Limitation:** the synthetic fault size (20 mΩ) is close to the real anomaly, and it only adds resistance, no
# capacity loss.

# %% [markdown]
# # 7. Final threshold, frozen before testing
#
# Same frame as Model 0 and Model 1. Every training pack gets an honest healthy score from the fold where it was held
# out. From these 10 packs we build two thresholds:
# - **one k**: highest held-out score of all cycles × margin;
# - **per age**: highest held-out score in a sliding window of 10 cycles around cycle n × margin.
#
# An alarm is "score / k > 1". The test score is the mean of the 5 fold CNNs.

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
# ## Key plot: false alarms vs. margin
#
# How many false alarms would a new healthy pack get? Leave one pack out: the threshold is built from 9 packs and
# applied to the 10th, for every pack and several margins.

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
# **What we see:** one k is already below 1 % without margin. Per age needs margin 1.2 to get below 1 %.
# → **margin 1.0 for one k, 1.2 per age** (entered by hand below).

# %%
# ===== ENTER BY HAND: one margin per variant from the plot above =====
MARGIN_ONE = 1.0      # one k:   already at 1.0 clearly below 1 %
MARGIN_AGE = 1.2      # per age: 1.0 is above 1 %, 1.2 clearly below

k_one = MARGIN_ONE * thresholds(cv_scores, per_age=False)
k_age = MARGIN_AGE * thresholds(cv_scores, per_age=True)

# %% [markdown]
# ## Key plot: held-out healthy scores and the two thresholds

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cycles, cv_scores.T, color=GREY, lw=0.7, alpha=0.7)
ax.plot(cycles, k_one, color=DARK, ls="--", label=f"one k (margin {MARGIN_ONE})")
ax.plot(cycles, k_age, color=TEAL, lw=2, label=f"per age (margin {MARGIN_AGE})")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score [mV]"); ax.legend()
plt.tight_layout(); save(fig, "step7_thresholds"); plt.show()

# %% [markdown]
# **What we see:** up to cycle 50 the healthy scores stay below about 15 mV and the per-age threshold follows them
# closely. One k is set by a single outlier around cycle 80 and is far too high for young cycles. From cycle 70 the
# per-age threshold is even higher than one k, where the healthy scores scatter most.

# %% [markdown]
# # 8. Test: evaluation as in Model 0 and Model 1
#
# Only now are the test packs used, once, with the frozen thresholds. The evaluation functions are copied unchanged
# from the Model 0/1 notebooks: confusion matrix per pack, first alarm, AMOC.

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
# (a) The 10 test packs against the frozen thresholds. (b) AMOC: for every possible threshold, false alarms on normal
# test cycles (x) vs. mean first alarm of the abnormal packs (y); the dot is our operating point.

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
# **What we see**
# - All 5 abnormal packs are flagged, no normal pack (5 TP, 0 FP) with both thresholds.
# - Per age the first alarms come at cycles 5–17 (mean about 11); one k only around cycles 60–100, because the
#   abnormal packs reach the one-k line only late.
# - (b) The per-age curve is below the one-k curve everywhere: at the same false-alarm rate it alarms earlier
#   (≤ 1 % false alarms: about 6 vs. 30 cycles).
# - The worst cell at every first alarm is cell 0, the right one.

# %% [markdown]
# ## Summary figure for the slides: ROC/PRC vs. AMOC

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
# **What we see:** per pack both variants reach AUROC = 1, and per cycle they are almost equal, so ROC/PRC cannot rank
# them. The AMOC shows the difference that matters: how early, at which false-alarm rate.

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
# - **Result:** with the per-age threshold the CNN flags all 5 abnormal packs and no normal pack, first alarm at about
#   cycle 11, and always points to the right cell.
# - **Main message:** the architecture changes made little difference; the gain comes from a threshold that follows the
#   healthy aging.
# - **What the CNN adds** over Model 0/1: an absolute reference, how low a healthy cell may be at this current, charge
#   and age. Normal test packs score a bit higher than the training packs (small domain shift between packs, L10).
# - **Limitations:** only 10 healthy packs for the threshold; the synthetic fault (L12) uses a little knowledge of the
#   real anomaly and models only resistance; the test score is a mean of 5 CNNs and therefore a bit smoother than the
#   held-out scores.
# - **Roadmap question:** compare the AMOC numbers with Model 1 ("gap per ampere, per age").
