# Step 2: train/validation split by pack, input windows (I, Q, cycle) and target, key plot "what the CNN sees"

md(r"""
# 3. Input and target of the regression

The CNN predicts the voltage of a healthy cell at time t from a window of the last L time steps (L7, regression
residual). Measured minus predicted voltage is the residual; it becomes negative for a cell that ages faster.

## 3.1 Train / validation split by pack

We split the 10 training packs into 8 for training and 2 for validation, always **by pack** (cycles of one pack are
too similar, a cycle split would leak). Same folds as the group: `KFold(5, shuffle=True, random_state=42)`. Here we
use fold 0; all 5 folds come in section 6.
""")
code(r"""
from sklearn.model_selection import KFold

N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(kfold.split(np.arange(n_packs)))      # list of (train pack indices, validation pack indices)

train_packs, val_packs = folds[0]
test_packs = np.arange(len(names_test))
print("training packs:  ", [str(names_trv[p]) for p in train_packs])
print("validation packs:", [str(names_trv[p]) for p in val_packs])
""")

md(r"""
## 3.2 The three input channels

Plot 2(c) showed that the current alone is not enough. At every position of the window the CNN gets:
- **current I**: the load and its steps;
- **removed charge Q** (running sum of the current in the cycle): the state of charge;
- **cycle number**: the age.

The CNN does **not** get the cell index (the faulty cell is always cell 0, a shortcut) or the other cells' voltages.

The window length L starts at 20 and is tuned in section 6. Before the start of a cycle the window is filled with
"at rest" (I = 0, Q = 0). Early-stop cycles are removed from training, but scored later.
""")
code(r"""
# ===== SET HERE: input window =====
HP["window"] = 20      # L: number of past time steps the CNN sees for one prediction (plot 2(d): reaction after 1 step)
""")
code(r"""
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
""")

md(r"""
## 3.3 One model for all cells: the target is the cell-mean voltage

All 10 cells of a pack get the same input, so the CNN can only predict one voltage per time step. Training on all 10
cells gives the same model as training on their mean voltage, so we use the mean (10× fewer samples). The residual is
then computed for every cell separately.
""")
code(r"""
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
""")

md(r"""
## Key plot: what the CNN sees

(a) One cycle with three example windows (shaded) and their target voltage (red dot). (b)–(d) The three input
channels inside these windows; position 0 is the target time.
""")
code(r"""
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
""")
md(r"""
**What we see**
- Every window ends at the target time: the CNN never sees the future.
- At t = 5 the window reaches back before the cycle and is filled with "at rest" (current 0).
- Q separates windows with the same current but a different state of charge; the cycle number is constant inside a
  window and gives the age.
""")
