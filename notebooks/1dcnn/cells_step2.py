# Step 2: train/validation split by pack, input windows (I, Q, cycle) and target, key plot "what the CNN sees"

md(r"""
# 3. Input and target of the regression

**Idea (L7, regression residual).** We learn a function $f$ that predicts the voltage of a healthy cell at time $t$
from what happened before:

$$\hat V(t) = f\big(\text{inputs at } t-L+1, \dots, t\big), \qquad r_c(t) = V_c(t) - \hat V(t)$$

$L$ is the **window length**. A cell that ages faster has a larger internal resistance, so under load its voltage is
lower than predicted and the residual $r_c(t)$ becomes negative.

## 3.1 Train / validation split by pack

We split the 10 normal train_val packs into 8 training packs and 2 validation packs. **Always by pack, never by
cycle:** cycles of the same pack are very similar, so a cycle split would let the model see almost the same data in
training and validation (leakage). The validation packs are used for early stopping of the CNN and later for the
threshold. We use the same folds as the rest of the group: `KFold(5, shuffle=True, random_state=42)` over the packs.
Here we work with the first fold; the other folds come in the hyper-parameter search.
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

Plot 2(c) showed that the current alone does not determine the voltage. We therefore give the CNN three channels at
every position of the window:

| channel | meaning | why |
|---|---|---|
| $I(t)$ | pack current in A | the $I \cdot R$ drop and the reaction to each step (plot 2(d): one step delay) |
| $Q(t) = \sum_{\tau \le t} I(\tau)$ | removed charge since the start of the cycle (A × time step) | the state of charge: the open-circuit voltage falls as the cell empties (spread inside one colour in 2(c)) |
| cycle number | 0 … 99 | the age: resistance and capacity change over life (colour order in 2(c)) |

**What we do *not* give the CNN:** the cell index (the faulty cell is always cell 1, a shortcut) and the voltages of
the other cells (the model should describe a healthy cell from the load alone).

**Window length $L$ (`HP["window"]`, start value 20).** The long history is already summarised in $Q$, so the window only has
to show the short-term dynamics: the current step (about 10 time steps) and the one before, with the relaxation.
$L$ is a hyper-parameter: we test 10, 20 and 40 later with cross-validation, together with kernel size and depth,
because the CNN can only use inputs inside its receptive field.

**Start of the cycle.** For the first time steps the window reaches back before the cycle. We fill these positions
with "at rest": $I = 0$, $Q = 0$, same cycle number. Time step 0 itself is the rested voltage before the current is
applied, so we do not use it as a target ($t \ge 1$).

**Early-stop cycles** (current drops to 0 A before the end) are removed from training: the model should not learn
these special cases as normal. We still score them later.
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

All 10 cells of a pack get exactly the same input (same current, same $Q$, same cycle). The CNN can therefore only
predict *one* voltage per time step, the voltage of a "typical healthy cell". If we trained on all 10 cells, the mean
squared error would be

$$\frac{1}{10}\sum_{c=1}^{10} \big(V_c - \hat V\big)^2 = \big(\bar V - \hat V\big)^2 + \underbrace{\frac{1}{10}\sum_c (V_c - \bar V)^2}_{\text{does not depend on the model}}$$

so it is minimal when $\hat V$ hits the **mean voltage of the cells** $\bar V$. Training on $\bar V$ gives the same
model with 10× fewer samples. In the training packs all cells are healthy, so $\bar V$ is a healthy voltage.
The residual is computed later for every cell separately.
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

**Why this plot?** Before building the network we check that the windows are built correctly (no look into the
future, correct padding at the start of the cycle) and that the three channels carry the information we expect.

- **(a)** One cycle of a training pack: current (black) and cell-mean voltage (blue). Three example target times
  $t$ are marked; the shaded area is the window of $L$ steps the CNN sees to predict the voltage at $t$ (red dot).
- **(b)–(d)** The three channels of these windows. The last position of each window is the target time.
- **(e)** Why we standardize the channels later: the raw ranges are very different ($I$ up to 5, $Q$ up to a few
  hundred, cycle up to 99).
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
## Think
- (a), (b): For $t = 5$ the window reaches back before the cycle. Is the padding ($I = 0$) what the cell really
  experienced? Does any window contain a position *after* $t$?
- (c): $Q$ grows during the cycle. Two windows with the same current pattern but different $Q$ should give different
  voltages. Can you see this in (a)?
- (d): The cycle number is constant inside a window. Why is it still useful as a sequence channel and not only as an
  extra number?
- (e): What would happen in training if we did not standardize the channels?
""")
