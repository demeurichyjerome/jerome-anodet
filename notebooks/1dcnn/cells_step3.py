# Step 3: causal 1D-CNN (as in 09a), standardization, training with early stopping, key plot learning curves + prediction

md(r"""
# 4. The causal 1D-CNN

**Why a CNN (L9)?** The voltage drop is a *product* $I \cdot R(\text{age})$, and after each current step the voltage
relaxes with a shape that depends on the state of charge. A linear model cannot learn such interactions, a neural
network can. We use the causal 1D-CNN of notebook 09a:
- **Convolutions** slide the same small filter (length = kernel size $k$) over the window. *Local connections* and
  *shared weights* are a good prior for time series: a current step is recognised in the same way wherever it happens
  in the window, with far fewer parameters than a dense network on all positions.
- **Causal:** padding only on the left, so the output at position $t$ depends only on inputs up to $t$. Physically
  right: the voltage cannot depend on future current.
- **Receptive field** (L9) of $d$ conv layers (depth) with kernel size $k$ (no dilation): $R = 1 + d\,(k-1)$. Inputs older than
  the receptive field cannot influence the prediction, even if they are in the window.
- A filter always covers **all three channels**, so it can combine current, charge and age (the interaction
  current × age).
- **Head:** a linear layer on the last time step of the last convolution = the prediction for the target time $t$.

**Starting configuration** (cell "SET HERE: network architecture" below): depth $d$ = 3, kernel $k$ = 5, 16 filters, no dropout → $R$ = 13
time steps. This covers the current
step and the relaxation after it (plot 2(d)). Window length, kernel, depth and filters are tuned later with
cross-validation, **one change at a time** (09b).

*Runtime:* one training takes roughly 20–60 s on a Colab CPU; a GPU runtime (Runtime → Change runtime type) is faster.
""")
code(r"""
# ===== SET HERE: network architecture =====
HP["depth"] = 3        # d: number of causal convolution layers (depth, L9)
HP["kernel"] = 5       # k: kernel size = filter length; receptive field R = 1 + d * (k - 1)
HP["filters"] = 16     # number of filters per layer
HP["dropout"] = 0.0    # dropout after every convolution (0 = off), tested in section 4.3
""")
code(r"""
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
""")

md(r"""
## 4.1 Training

- **Standardization** of every input channel and of the target with the mean and standard deviation of the
  **training packs only** (the validation and test packs must not influence the preprocessing, otherwise information
  leaks).
- **Loss:** mean squared error (MSE) on the standardized cell-mean voltage. **Optimizer:** Adam with start learning
  rate `HP["lr"]` and mini-batches of `HP["batch_size"]` samples.
- **Learning-rate schedule (`ReduceLROnPlateau`):** if the validation loss has not improved for `HP["lr_patience"]`
  epochs, the learning rate is multiplied by `HP["lr_factor"]`. Our first run (fixed learning rate, at most 25
  epochs) had jumpy learning curves and was still improving at the last epoch; more epochs and smaller steps late in
  training should help with both.
- **Early stopping** as in 09a: after every epoch we compute the loss on the validation packs. If it has not improved
  for `HP["patience"]` epochs (at most `HP["max_epochs"]`), we stop and restore the weights of the best epoch. This
  prevents overfitting without having to guess the number of epochs.
- Besides the MSE we also store the **RMSE in mV** per epoch: the same information, but in a unit we can compare with
  the anomaly (40–90 mV). This is our counterpart of the "accuracy" curve of a classifier.
- Seeds for numpy, random and torch are fixed, so a run is reproducible (on the same hardware).
""")
code(r"""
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
""")
code(r"""
# ===== SET HERE: training =====
# Look at the learning curves in the plot below: if they jump a lot, try a smaller learning rate;
# if the best epoch is close to max_epochs, allow more epochs.
HP["lr"] = 1e-3          # start learning rate of Adam
HP["batch_size"] = 512   # samples per mini-batch
HP["max_epochs"] = 60    # upper limit for the number of epochs
HP["patience"] = 8       # early stopping: stop after this many epochs without improvement on validation
HP["lr_factor"] = 0.5    # learning rate is multiplied by this factor ...
HP["lr_patience"] = 3    # ... after this many epochs without improvement (ReduceLROnPlateau)
""")
code(r"""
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
""")

md(r"""
## Key plot: learning curves and prediction

**Why this plot?** Before we use the residual as an anomaly score we must trust the model on healthy data.
- **(a)** Learning curves: does the training converge? Are training and validation loss close (no overfitting)? Where
  did early stopping stop? The grey steps show when the learning rate was reduced.
- **(b)** Predicted vs. measured cell-mean voltage on the validation packs (never used for the weights). Points on the
  diagonal = perfect prediction. Where are the largest errors?
- **(c), (d)** One late cycle (90): the 10 measured cells and the CNN prediction (black dashed), for a healthy
  validation pack and for an abnormal test pack. The cell with the most negative mean residual is red. The model is
  the same in both panels; it never saw an abnormal pack.
""")
code(r"""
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
""")
md(r"""
## Think
- (a): Is there a gap between training and validation loss? Did early stopping stop at the minimum, or would more
  epochs help?
- (b): Is the error the same for all voltages and all cycles (colours)? Where is the prediction worst, and why could
  that be (start of the cycle, end of discharge, steep part of the OCV curve)?
- (c), (d): Is the remaining error of the model small compared with the anomaly (40–90 mV in late cycles)? Does the
  prediction follow the healthy (blue) cells in the abnormal pack, so that the red cell stands out?
- Remember L9: a *better prediction* is not automatically a *better detector*. We will choose the final
  configuration by detection quality, not by RMSE.
""")
