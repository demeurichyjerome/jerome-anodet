# Step 1: title, imports, data, the feature (deviation from the pack median)

md(r"""
# Detecting accelerated aging in Li-ion battery packs with CUSUM (Model 4, method not from the course)

**Dataset 7.** Each pack has 10 cells in series, 100 discharge cycles, 80 time steps per cycle: one pack current and
10 cell voltages. The 10 training packs are all normal; the test set has 5 normal and 5 abnormal packs, where one cell
ages faster. Labels exist only per pack.

**Approach.** A faster-aging cell is only slightly worse than its neighbours at first, but in *every* cycle. A
threshold per cycle (Model 0, Model 1) has no memory and misses such a small, lasting shift for a long time.
**CUSUM** (cumulative sum, Page 1954) is a change-point detector: it adds up small deviations from cycle to cycle and
raises an alarm when the sum is large enough. CUSUM was not covered in the course; it is our "new" method.

As in the other models we have no faulty training data, so this is **novelty detection** (L5): all reference values
and the alarm limit come from healthy packs only.

**Questions**
1. Can we tell abnormal from normal packs?
2. How early (which cycle) is the first alarm, at a fixed false-alarm rate?
3. Which cell is responsible, and when did its change start?

**Content:** 1 data · 2 the feature · 3 baseline and spread per age · 4 the CUSUM · 5 alarm limit h ·
6 choosing the tolerance k · 7 final setting · 8 test · 9 summary
""")
md("## Imports")
code(r"""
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
""")
md(r"""
# 1. Load the data

We load the arrays prepared by the course loader, with the same loading cell as Model 0, 1 and 3.
`I` is the pack current (packs, cycles, 80), `V` the 10 cell voltages (packs, cycles, 80, 10), `meta` the pack names
with the label.
""")
code(r"""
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
cycles = np.arange(1, n_cycles + 1)          # cycle numbers 1 ... 100 for plots (as in Model 0/1)
print("train_val  I:", I_trv.shape, " V:", V_trv.shape, " abnormal packs:", y_trv.sum())
print("test       I:", I_test.shape, " V:", V_test.shape, " abnormal packs:", y_test.sum())
print()
for n, y in zip(names_test, y_test):
    print(f"  {n:<20s} label = {y}")
""")
md(r"""
### Sanity checks

We check for missing values and plausible ranges, and count the cycles where the tester stops the discharge early
(current drops to 0 A). In these early-stop cycles CUSUM does not add anything (see section 4).
""")
code(r"""
def early_stop_mask(I):
    # (packs, cycles): True if the current hits 0 A inside the window
    return (I == 0).any(axis=2)


for split, I, V in [("train_val", I_trv, V_trv), ("test", I_test, V_test)]:
    print(f"{split:<10s} NaNs: {np.isnan(V).sum() + np.isnan(I).sum()}"
          f" | I range {I.min():.2f} to {I.max():.2f} A"
          f" | V range {V.min():.3f} to {V.max():.3f} V"
          f" | cycles with early stop: {early_stop_mask(I).sum()}")
""")
md(r"""
# 2. The feature: how far does a cell lie below its pack?

CUSUM needs **one number per cell and cycle**. All cells of a pack carry the same current, so the load profile
cancels when we compare a cell with the **median of its pack** at the same time step (Model 0 and 1 use the same
idea). The median, not the mean, because a faulty cell would pull the mean towards itself.

**Feature x** = mean over the time steps with current of (cell voltage − pack median), in mV. Negative = the cell is
weaker than its pack. It does not depend on the cell position, so the shortcut "the faulty cell is always cell 0"
cannot be learned.
""")
code(r"""
def cell_feature(I, V):
    # I: (packs, cycles, steps), V: (packs, cycles, steps, cells) -> x: (packs, cycles, cells) in mV
    dev = V - np.median(V, axis=3, keepdims=True)                 # deviation from the pack median per time step
    on = (I > 0)[..., None]                                       # only time steps with current
    return 1000.0 * (dev * on).sum(axis=2) / np.maximum(on.sum(axis=2), 1)


x_trv = cell_feature(I_trv, V_trv)
x_test = cell_feature(I_test, V_test)
print("x train_val:", x_trv.shape, "| x test:", x_test.shape)
print(f"healthy training packs: x from {x_trv.min():.1f} to {x_trv.max():.1f} mV")
""")
md(r"""
## Key plot: one cycle and the feature over the life of two healthy packs

(a) One late cycle of a healthy training pack: deviation of every cell from the pack median per time step.
(b), (c) The feature x of all 10 cells over the 100 cycles for two healthy training packs.
""")
code(r"""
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
""")
md(r"""
**What we see**
- (a) Even in a healthy pack the cells spread by up to ±30 mV at high current in a late cycle; the feature x
  summarises every cell into one number per cycle (dotted line: x of the lowest cell, about −8 mV).
- (b), (c) Healthy cells do **not** sit at 0. In cycles 1–10 they lie between −11 and +9 mV from their pack, come
  together around cycle 20 and then fan out again; single healthy cells reach −30 mV late in life. A CUSUM on x would
  add up a constant offset forever. We therefore measure every cell against **its own start** (section 3).
- The spread of x is about 4 mV in cycles 1–10 and about 9 mV in cycles 91–100, and in between it is smaller. A fixed
  scale does not fit all ages, so we use a **spread per age** (section 3).
""")
