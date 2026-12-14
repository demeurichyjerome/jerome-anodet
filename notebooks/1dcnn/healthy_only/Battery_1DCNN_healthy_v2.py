# %% [markdown]
# # Detecting accelerated aging in Li-ion battery packs with a causal 1D-CNN (Model 3, healthy-only tuning)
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
# - Section 6 compares designs by this prediction error and by how low a threshold on healthy packs can be.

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
# # 6. Choosing the hyperparameters with healthy data only
# 
# **Problem.** All training packs are healthy and the test packs must stay untouched, so we have no faulty data to
# choose the hyperparameters.
# 
# **Idea.** A good detector gives **small and calm scores on healthy packs**: then the threshold can be low and an
# anomaly is seen earlier. We therefore choose with two metrics on the held-out healthy validation packs (5-fold CV):
# - **validation RMSE** of the voltage prediction in mV (as in NB 09b);
# - **threshold level**: mean over the cycles of the per-age threshold built from the healthy validation scores (the
#   same threshold as in section 7), in mV.
# 
# Both: lower = better. **Protocol (NB 09b):** one design choice per experiment; the best value is read from the plot and
# **entered by hand**; if two values overlap within the error bars, we take the simpler model.

# %%
HALF = 5                                               # per-age window: cycles n-5 ... n+4 (as in Model 1)


def per_age_threshold(scores, half=HALF):
    # scores: healthy pack scores (packs, cycles) -> threshold per cycle = max in the sliding window of cycles
    return np.array([scores[:, max(0, n - half):n + half].max() for n in range(scores.shape[1])])


def train_fold(config, fold, seed=SEED):
    # train on the 8 training packs of a fold; score the 2 healthy validation packs with this CNN
    tr, va = folds[fold]
    L = config["window"]
    Xr_tr, yr_tr = training_rows(cnn_inputs(I_trv, tr, L), cell_targets(V_trv, tr), I_trv, tr)
    Xr_va, yr_va = training_rows(cnn_inputs(I_trv, va, L), cell_targets(V_trv, va), I_trv, va)
    out = train_cnn(config, Xr_tr, yr_tr, Xr_va, yr_va, seed=seed)
    R = cell_targets(V_trv, va) - cnn_predict(out, I_trv, va)[..., None]
    cut = early_stop_mask(I_trv, va)
    scores, _ = pack_scores(cell_scores(R), cut)
    return {"model_out": out, "val_packs": va, "scores": scores,
            "rmse": rmse(R, ~cut), "thr": per_age_threshold(scores).mean()}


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
        e, t = mean_std(out[label], "rmse"), mean_std(out[label], "thr")
        print(f"{label.replace(chr(10), ' '):<16s} val RMSE {e[0]:5.1f} ± {e[1]:4.1f} mV   "
              f"threshold level {t[0]:5.1f} ± {t[1]:4.1f} mV   ({time.time() - t0:.0f} s)")
    return out


def plot_metrics(axes, labels, results):
    for ax, key, ylabel in [(axes[0], "rmse", "Validation RMSE [mV], lower = better"),
                            (axes[1], "thr", "Threshold level [mV], lower = better")]:
        vals = np.array([mean_std(results[l], key) for l in labels])
        ax.errorbar(labels, vals[:, 0], yerr=vals[:, 1], marker="o", capsize=4, color="tab:blue")
        for x, v in enumerate(vals):
            ax.annotate(f"{v[0]:.1f}", (x, v[0]), textcoords="offset points", xytext=(8, 4), fontsize=9)
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_xmargin(0.15)


def plot_experiment(results, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    plot_metrics(axes, list(results), results)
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
# **What we see:** all four windows are close. L = 10 has the lowest validation RMSE (11.0 ± 2.4 mV) and the lowest threshold level (18.9 ± 4.4 mV); L = 5, 20 and 40 lie between 11.3 and 11.8 mV and 19.4 to 19.9 mV. The error bars overlap, so the window is not critical. A longer window brings no gain and costs training time (L = 40 took about 6 times longer than L = 5). We take **L = 10**.

# %%
# ===== ENTER BY HAND: best window from the plot above =====
CHOSEN_WINDOW = 10

# %% [markdown]
# ## 6.2 Experiment 2: kernel size k × depth d
# 
# Together they set the receptive field (L9): (3, 1) → 3, (5, 1) → 5, (3, 3) → 7, (5, 3) → 13, (5, 5) → 21 time steps.
# The candidates are sorted by receptive field; d = 1 (a single conv layer) tests whether depth is needed at all.

# %%
CANDIDATES = [(3, 1), (5, 1), (3, 3), (5, 3), (5, 5)]   # <- SET HERE: (kernel size k, depth d) to compare
exp_kl = run_candidates({f"k={k}, d={d}": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=k, depth=d, dropout=0.0)
                         for k, d in CANDIDATES})
plot_experiment(exp_kl, "Experiment 2: kernel size k x depth d")

# %% [markdown]
# **What we see:** a single conv layer is clearly worse: d = 1 gives RMSE 14.4 (k = 3) and 12.9 mV (k = 5) and threshold levels of 22.2 and 21.3 mV. From d = 3 on the designs are practically equal: RMSE 11.1, 11.0 and 10.9 mV, threshold level 19.0, 18.9 and 19.2 mV, all well inside the error bars. So depth helps, but a receptive field larger than 7 does not, because the voltage mainly reacts to the last few current steps. Following the "simplest model that is as good" rule (NB 09b) we take **k = 3, d = 3** (receptive field 7, about 1,750 parameters).

# %%
# ===== ENTER BY HAND: best kernel size k and depth d from the plot above =====
CHOSEN_KERNEL, CHOSEN_DEPTH = 3, 3

# %% [markdown]
# ## 6.3 Experiment 3: number of filters

# %%
CANDIDATES = [8, 16, 32, 64]         # <- SET HERE: numbers of filters to compare
exp_filters = run_candidates({f"{f} filters": dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL,
                                                   depth=CHOSEN_DEPTH, filters=f, dropout=0.0)
                              for f in CANDIDATES})
plot_experiment(exp_filters, "Experiment 3: number of filters")

# %% [markdown]
# **What we see:** more filters lower the prediction error step by step: RMSE 13.7 (8), 11.1 (16), 10.6 (32) and 9.5 mV (64). The threshold level does not follow all the way: 20.9, 19.0, 18.3 and 18.9 mV. 64 filters predicts healthy packs more precisely, but its highest healthy scores are not lower, so the threshold does not drop any more, and it has about 4 times the parameters of 32 and trains about 1.7 times as long. 32 filters is the best on the threshold level and has a small spread (± 1.4 mV RMSE, ± 2.6 mV threshold). We take **32 filters**.

# %%
# ===== ENTER BY HAND: best number of filters from the plot above =====
CHOSEN_FILTERS = 32

# %%
FINAL_CONFIG = dict(BASE_CONFIG, window=CHOSEN_WINDOW, kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH,
                    filters=CHOSEN_FILTERS, dropout=0.0)
final_results = run_candidates({"chosen CNN": FINAL_CONFIG})["chosen CNN"]       # from the cache if already trained
print("final configuration:", FINAL_CONFIG, "| receptive field:", receptive_field(FINAL_CONFIG))

# %% [markdown]
# ## 6.4 Accepted design changes, step by step
# 
# The result after every accepted change (style of L10), from the start configuration to the final CNN.

# %%
steps = {"start\n(section 4)": BASE_CONFIG,
         f"window {CHOSEN_WINDOW}": dict(BASE_CONFIG, window=CHOSEN_WINDOW),
         f"k = {CHOSEN_KERNEL},\nd = {CHOSEN_DEPTH}": dict(BASE_CONFIG, window=CHOSEN_WINDOW,
                                                         kernel=CHOSEN_KERNEL, depth=CHOSEN_DEPTH),
         f"{CHOSEN_FILTERS} filters": FINAL_CONFIG}
step_results = run_candidates(steps)                                     # all from the cache
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_metrics(axes, list(steps), step_results)
fig.suptitle("Accepted CNN design changes (mean ± std over 5 folds)")
plt.tight_layout(); save(fig, "step6_design_changes"); plt.show()

# the same as a table (style of NB 06b)
pd.DataFrame({"val RMSE [mV]": [f"{mean_std(r, 'rmse')[0]:.1f} ± {mean_std(r, 'rmse')[1]:.1f}" for r in step_results.values()],
              "threshold level [mV]": [f"{mean_std(r, 'thr')[0]:.1f} ± {mean_std(r, 'thr')[1]:.1f}" for r in step_results.values()]},
             index=[k.replace("\n", " ") for k in step_results])

# %% [markdown]
# **What we see:** every accepted change helps a little: the validation RMSE goes from 11.8 (start) to 11.0 (window 10), 11.1 (k = 3, d = 3, same error with a smaller model and less spread) and 10.6 mV (32 filters); the threshold level from 19.8 to 18.3 mV. In total about 1 mV lower, inside the fold spread. The start configuration was already a reasonable design; tuning makes the CNN a bit more precise and more stable over the folds, not fundamentally different.
# 
# ## 6.5 Robustness over seeds
# 
# L10: robustness is a valid metric, not only the mean. We train the final CNN with 3 seeds (other start weights and
# batch order; same folds).

# %%
SEEDS = [7, 42, 123]                 # <- SET HERE: seeds to compare (42 = SEED is already in the cache)
seed_results = {s: final_results if s == SEED else [train_fold(FINAL_CONFIG, f, seed=s) for f in range(N_FOLDS)]
                for s in SEEDS}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, key, ylabel in [(axes[0], "rmse", "Validation RMSE [mV]"), (axes[1], "thr", "Threshold level [mV]")]:
    per_seed = np.array([mean_std(seed_results[s], key)[0] for s in SEEDS])
    for i, s in enumerate(SEEDS):
        ax.plot(i, per_seed[i], "o", ms=8, label=f"seed {s}")
    ax.errorbar(len(SEEDS), per_seed.mean(), yerr=per_seed.std(), fmt="o", color="k", capsize=5, label="mean ± SD")
    ax.set_xticks(range(len(SEEDS) + 1), [f"seed {s}" for s in SEEDS] + ["mean"])
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
    print(f"{key:5s}", "  ".join(f"seed {s}: {v:.2f}" for s, v in zip(SEEDS, per_seed)),
          f"| mean {per_seed.mean():.2f} ± {per_seed.std():.2f}")
fig.suptitle(f"Final CNN over {len(SEEDS)} seeds (each point: mean over 5 folds)")
plt.tight_layout(); save(fig, "step6_seeds"); plt.show()

# %% [markdown]
# **What we see:** the three seeds (7, 42, 123) give validation RMSE 9.89, 10.59 and 10.14 mV (mean 10.21 ± 0.29 mV) and threshold level 18.76, 18.31 and 18.52 mV (mean 18.53 ± 0.18 mV). The spread over seeds is much smaller than the spread over folds (± 1.4 and ± 2.6 mV), so the result does not depend on a lucky start of the training.
# 
# **Limitation:** both metrics only look at healthy data. They assume that a real anomaly gives about the same residual
# for all candidates; a very flexible model could also "explain away" a faulty cell, which these metrics cannot see.

# %% [markdown]
# # 7. Final threshold, frozen before testing
# 
# Same frame as Model 0 and Model 1. Every training pack gets an honest healthy score from the fold where it was held
# out. From these 10 packs we build two thresholds:
# - **one k**: highest held-out score of all cycles;
# - **per age**: highest held-out score in a sliding window of 10 cycles around cycle n.
# 
# No margin is added: the threshold is exactly the highest score that a healthy pack reached.
# 
# An alarm is "score / k > 1". The test score is the mean of the 5 fold CNNs.
# 
# **Overlap of the validation data:** the held-out packs used here are the same validation packs that were used in
# section 6 to choose the CNN (window, k, d, filters) and for early stopping. The threshold is therefore built on data
# that already influenced the model choice, which can make it slightly too low (optimistic). A clean separation would
# need nested cross validation (an outer loop that repeats sections 6 and 7 without the held-out pack), which is about
# 10 times more training and was not done. The untouched test packs in section 8 check whether the threshold holds.

# %%
HALF = 5                                               # sliding window: cycles n-5 ... n+4 (as in Model 1)


def window(n):
    return list(range(max(0, n - HALF), min(n_cycles, n + HALF)))


# held-out healthy scores of the 10 training packs, (10, cycles)
cv_scores = np.zeros((n_packs, n_cycles))
for r in final_results:
    cv_scores[r["val_packs"]] = r["scores"]


def thresholds(cv, per_age):
    # k per cycle (cycles,)
    if per_age:
        return np.array([cv[:, window(n)].max() for n in range(n_cycles)])
    return np.full(n_cycles, cv.max())

# %% [markdown]
# ## How many false alarms would a new healthy pack get?
# 
# Leave one pack out: the threshold is built from 9 packs and applied to the 10th, for every pack. This only uses the
# held-out scores, nothing is trained again.

# %%
for per_age, name in [(False, "one k"), (True, "per age")]:
    fa = [(cv_scores[p] > thresholds(np.delete(cv_scores, p, axis=0), per_age)).mean() for p in range(n_packs)]
    print(f"{name:8s} estimated false alarms on a new healthy pack: {100 * np.mean(fa):.1f} % of cycles")

k_one = thresholds(cv_scores, per_age=False)
k_age = thresholds(cv_scores, per_age=True)

# %% [markdown]
# **What we see:** a new healthy pack would get alarms in about 0.3 % of its cycles with one k and about 2.1 % with the per-age threshold. Without a margin the per-age threshold is tight: it follows the healthy scores closely, so a new healthy pack that is a bit noisier than the 9 others crosses it now and then. This is the price for early detection; a margin above 1 would lower this estimate but delay the alarms.

# %% [markdown]
# ## Key plot: held-out healthy scores and the two thresholds

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cycles, cv_scores.T, color=GREY, lw=0.7, alpha=0.7)
ax.plot(cycles, k_one, color=DARK, ls="--", label="one k")
ax.plot(cycles, k_age, color=TEAL, lw=2, label="per age")
ax.plot([], [], color=GREY, label="held-out healthy packs")
ax.set_xlabel("cycle"); ax.set_ylabel("pack score [mV]"); ax.legend()
plt.tight_layout(); save(fig, "step7_thresholds"); plt.show()

# %% [markdown]
# **What we see:** up to cycle 50 the healthy scores stay below 17 mV and the per-age threshold follows them (9 to 17 mV). One k is 52.3 mV, set by a single pack around cycle 80, and is far too high for young cycles. From cycle 50 on the healthy scores scatter more and the per-age threshold rises to the same 52 mV at the end of life.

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
ax.plot(cycles, k_one, color=DARK, ls="--", label="one k")
ax.plot(cycles, k_age, color=TEAL, lw=2, label="per age")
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
# - All 5 abnormal packs are flagged and no normal pack (5 TP, 0 FP) with both thresholds. The highest normal test score reaches 84 % of the per-age threshold.
# - Per age the first alarms come at cycles 17, 7, 5, 16 and 14 (mean 11.8); one k only at cycles 46 to 79 (mean 60.8), because the abnormal packs reach the one-k line of 52 mV only late (late scores 38 to 55 mV).
# - (b) The per-age curve is below the one-k curve: at ≤ 1 % false alarms it alarms at cycle 6.6 on average, one k at 29.2.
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
# **What we see:** per pack both variants reach AUROC = 1, and per cycle they are almost equal (0.92 and 0.94), so ROC/PRC cannot rank them. The AMOC shows the difference that matters: how early, at which false-alarm rate.

# %% [markdown]
# ## Export for the group comparison

# %%
os.makedirs("results", exist_ok=True)
np.savez("results/scores_model3_CNN.npz", test_raw=test_raw, k_one=k_one, k_age=k_age, cv_scores=cv_scores,
         test_names=names_test, y_test=y_test, config=str(FINAL_CONFIG))
print("saved results/scores_model3_CNN.npz")

# %% [markdown]
# # 9. Summary and discussion
# 
# - **Result:** with the per-age threshold (no margin) the CNN flags all 5 abnormal packs and no normal pack, first alarm at about cycle 12, and always points to the right cell. Final CNN: window 10, k = 3, d = 3, 32 filters, chosen with healthy data only.
# - **Main message:** apart from a too shallow CNN (d = 1) the architecture changes made little difference; the gain comes from a threshold that follows the
#   healthy aging.
# - **What the CNN adds** over Model 0/1: an absolute reference, how low a healthy cell may be at this current, charge
#   and age.
# - **Limitations:** only 10 healthy packs for the threshold; no margin, so a new healthy pack is estimated to get about 2 % false-alarm cycles per age; the same validation packs choose the CNN and set the threshold (no nested CV, see section 7); the hyperparameters were chosen with healthy data only
#   (no check that a design does not "explain away" a faulty cell); the test score is a mean of 5 CNNs and therefore a
#   bit smoother than the held-out scores.
# - **Roadmap question:** compare the AMOC numbers with Model 1 ("gap per ampere, per age").
