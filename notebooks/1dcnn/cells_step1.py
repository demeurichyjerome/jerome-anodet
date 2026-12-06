# Step 1: task, imports, data loading, sanity checks, first key plot (why we predict V from I)

md(r"""
# Detecting accelerated aging in Li-ion battery packs with a causal 1D-CNN

**Dataset 7** (AI for Anomaly Detection, ZHAW). Each pack has 10 cells in series. For every pack we have 100 discharge
cycles; each cycle is cut to 80 time steps of current $I(t)$ (one value per pack, because the cells are in series)
and 10 cell voltages $V_c(t)$.

**Task.** The 10 training packs are all normal. The test set has 5 normal and 5 abnormal packs, where one cell ages
faster than its neighbours. Labels exist only per pack (no cell label, no cycle label, no onset).
Because we have no faulty examples for training, this is a **novelty detection** problem (L5):
learn how a healthy cell reacts to the load, and use the deviation from that as anomaly score.

**Method: regression residual (L7) with a causal 1D-CNN (L9).** A model learns to predict the cell voltage from the
current history. On healthy cells the prediction is good. A cell that ages faster has a higher internal resistance,
so under load its voltage drops more than predicted: the **residual** measured − predicted becomes negative.

**Questions we want to answer**
1. Can we tell abnormal from normal packs?
2. *How early* (in which cycle) does the CNN raise the first alarm, at a fixed false-alarm rate?
3. Which cell is responsible?

## Content
1. Load the data, check it, and look at what drives the voltage.
2. Input and target of the regression (window of current history).
3. The causal 1D-CNN: build and train it on the training packs.
4. Check the model: learning curves and residuals.
5. From the residual to an anomaly score per cell, cycle and pack.
6. Threshold on healthy validation data and evaluation on the test packs.
""")

md(r"""
## Imports
""")
code(r"""
import glob
import os

import numpy as np
import matplotlib.pyplot as plt

# Fix the random seed so that every run gives the same numbers (important for the presentation).
SEED = 42
np.random.seed(SEED)

plt.rcParams["figure.dpi"] = 110
""")

md(r"""
## Hyperparameters: change them here

All settings of the CNN are collected in this one cell, so you never have to search the code. After a change, run the
notebook again from here (Runtime → Run after). What each value does is explained in the section given in brackets.
""")
code(r"""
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
    # ---- anomaly score and threshold (section 5) ----
    "threshold_percentile": 99,   # threshold = this percentile of the healthy validation pack scores
    # ---- candidates for the hyperparameter experiments (section 6) ----
    # The values you CHOOSE are entered by hand after each plot in section 6 (cells marked "ENTER BY HAND").
    "delta_r_max": 0.020,                          # synthetic fault: extra resistance in the last cycle, in Ohm
    "cand_window": [10, 20, 40],                   # experiment 1
    "cand_kernel_layers": [(3, 3), (5, 3), (5, 5)],  # experiment 2: (kernel, layers)
    "cand_filters": [8, 16, 32],                   # experiment 3
    "cand_smoothing": [1, 3, 5, 10],               # experiment 4: S cycles (1 = no smoothing)
}
print("receptive field:", 1 + HP["layers"] * (HP["kernel"] - 1), "time steps | window:", HP["window"])
""")

# ---------------------------------------------------------------------------
md(r"""
# 1. Load the data

The arrays were prepared by the course loader (`Dataset07_Battery_data_Loader.ipynb`) and are stored in our shared
Google Drive folder. We download the folder with `gdown` (pre-installed in Colab). If the download fails (e.g.
"Network is unreachable"), the cell mounts your Google Drive and searches it for the data instead.

Files we need (window = 80 time steps):

| file | shape | meaning |
|---|---|---|
| `I_<split>.npy` | (packs, cycles, 80) | pack current in A, shared by all cells |
| `V_<split>.npy` | (packs, cycles, 80, 10) | voltage of each of the 10 cells in V |
| `meta_<split>.npy` | (packs,) | pack names, they contain the label (`normal` / `abnormal`) |
""")
code(r"""
DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1szHa6KKKOFW9g2nm0vF89uoHcuAS4Vjt"
LOCAL_DIR = "battery_data"   # the folder is downloaded to here


def find_data_dir(root):
    # Search recursively for the folder that contains I_train_val.npy (works whatever the sub-folder is called).
    hits = glob.glob(os.path.join(root, "**", "I_train_val.npy"), recursive=True)
    return os.path.dirname(hits[0]) if hits else None


DATA_DIR = find_data_dir(LOCAL_DIR)
if DATA_DIR is None:
    try:                                             # 1st try: download the shared folder with gdown
        import gdown
        gdown.download_folder(DRIVE_FOLDER_URL, output=LOCAL_DIR, quiet=True)
        DATA_DIR = find_data_dir(LOCAL_DIR)
    except Exception as e:
        print("gdown download failed:", type(e).__name__)
if DATA_DIR is None:                                 # 2nd try: mount your Google Drive and search it
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_DIR = find_data_dir("/content/drive/MyDrive")
if DATA_DIR is None:
    raise FileNotFoundError("I_train_val.npy not found. If the data folder is only shared with you, add a shortcut "
                            "to 'My Drive' (right click on the folder -> Organize -> Add shortcut) and run this cell again.")

print("Data folder:", DATA_DIR)
""")
code(r"""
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
""")
md(r"""
### Sanity checks

Before modelling: are there missing values, and are the value ranges physically plausible?
A Li-ion cell should stay between about 2.5 V (fully discharged) and 4.2 V (full).
We also count cycles in which the current drops to 0 A: the tester stops a discharge early when one cell reaches its
lower voltage limit. These cycles will need special care later (the CNN would see "no load" and predict a high voltage).
""")
code(r"""
for split, I, V in [("train_val", I_trv, V_trv), ("test", I_test, V_test)]:
    early_stop = (I == 0).any(axis=2)          # (packs, cycles): True if the current hits 0 A inside the window
    print(f"{split:<10s} NaNs: {np.isnan(V).sum() + np.isnan(I).sum()}"
          f" | I range {I.min():.2f} to {I.max():.2f} A"
          f" | V range {V.min():.3f} to {V.max():.3f} V"
          f" | cycles with early stop: {early_stop.sum()} of {early_stop.size}")
""")

# ---------------------------------------------------------------------------
md(r"""
# 2. What drives the cell voltage?

The CNN will predict the voltage from the current. Before building it we check with two plots that this makes sense,
and which inputs it needs.

## Key plot: one cycle, and voltage vs. current over the whole life of the packs

**Why this plot?**
- **(a), (b)** One late cycle of a normal training pack and of an abnormal test pack: current on top, the 10 cell
  voltages below. Does the voltage follow the current steps? Is one cell visibly different?
- **(c)** Mean voltage of the 10 cells vs. the current at the same time step, for all training packs, coloured by
  cycle number. If the voltage depended only on the current, all points of one current level would lie on top of each
  other. A spread with the cycle colour means the model also needs the **age** (cycle number); a spread inside one
  colour means it needs the **history** within the cycle (removed charge, relaxation after a step).
- **(d)** How fast does the voltage react to a current step? We correlate the change of current $\Delta I(t)$ with
  the change of voltage $\Delta V(t+\text{lag})$ for different lags. This tells us how far back the CNN must look.
""")
code(r"""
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
""")
md(r"""
## Think
- (a), (b): Does every current step up give a voltage drop? Can you see the abnormal cell in a single raw cycle, or is
  the difference small compared with the load effect?
- (c): For one current level, how wide is the spread of the voltage? Is the spread ordered by colour (cycle), so that
  the CNN needs the cycle number as input? What else could explain the spread inside one colour?
- (d): At which lag is the correlation strongest? What does that mean for the window length and the causal padding of
  the CNN (the model may only look at the past)?
""")
