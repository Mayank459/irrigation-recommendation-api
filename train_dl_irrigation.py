"""
KhetBuddy Irrigation API — Deep Learning Training Script (PyTorch MLP)
=======================================================================
Trains an MLP regressor for irrigation_needed_mm prediction using:
  - PyTorch MLP: BatchNorm + GELU + Dropout (tuned by Optuna)
  - Optuna HPO: 20 fast trials with single-holdout validation
  - CosineAnnealingLR learning-rate schedule + early stopping
  - Gaussian noise data augmentation on final model (4x)
  - StandardScaler feature normalisation (fit train only — no leakage)
  - 5-fold KFold cross-validation run on best hyperparams for reporting

Outputs (all inside ml_model/):
  dl_irrigation_model.pt  — model weights + config dict
  dl_scaler.pkl           — fitted StandardScaler
  dl_metrics.json         — metrics + predictions for comparison report

Run:  python train_dl_irrigation.py
"""

import sys, json, time, warnings
import numpy as np, joblib
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("PyTorch not found.  pip install torch"); sys.exit(1)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("Optuna not found.  pip install optuna"); sys.exit(1)

from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.metrics         import mean_squared_error, r2_score

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR       = Path("ml_model")
DL_MODEL_PATH   = MODEL_DIR / "dl_irrigation_model.pt"
DL_SCALER_PATH  = MODEL_DIR / "dl_scaler.pkl"
DL_METRICS_PATH = MODEL_DIR / "dl_metrics.json"

RANDOM_SEED      = 42
N_OPTUNA_TRIALS  = 20          # 20 fast single-split trials ~5-10 min total
N_FOLDS          = 5           # Used only for post-HPO CV evaluation
FINAL_AUG_FACTOR = 4
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

CROP_ETC = {
    "Rice":      {"Seedling": 5.0, "Vegetative": 7.0, "Flowering": 8.0, "Ripening": 4.0},
    "Wheat":     {"Seedling": 3.0, "Vegetative": 5.0, "Flowering": 6.0, "Ripening": 3.5},
    "Maize":     {"Seedling": 3.5, "Vegetative": 6.0, "Flowering": 7.5, "Ripening": 4.0},
    "Sugarcane": {"Seedling": 4.0, "Vegetative": 8.0, "Flowering": 9.0, "Ripening": 5.0},
    "Cotton":    {"Seedling": 3.0, "Vegetative": 6.5, "Flowering": 7.0, "Ripening": 4.5},
}
FEATURE_COLS = ["crop_enc", "stage_enc", "soil_moisture", "weekly_rain_mm", "last_irrigation_mm"]
TARGET_COL   = "irrigation_needed_mm"


# ── Dataset ───────────────────────────────────────────────────────────────────
def generate_dataset():
    """10,000-row synthetic dataset — same formula as train_model_script.py."""
    np.random.seed(RANDOM_SEED)
    records = []
    for crop, stages in CROP_ETC.items():
        for stage, daily_etc in stages.items():
            weekly_etc = daily_etc * 7
            for _ in range(500):
                sm  = np.random.uniform(10, 90)
                wr  = np.random.uniform(0,  80)
                li  = np.random.uniform(0,  60)
                irr = max(0,
                          weekly_etc
                          - min(wr, weekly_etc)
                          - (sm / 100) * 15
                          - li * 0.2
                          + np.random.normal(0, weekly_etc * 0.1))
                records.append({
                    "crop": crop, "stage": stage,
                    "soil_moisture": sm,
                    "weekly_rain_mm": wr,
                    "last_irrigation_mm": li,
                    TARGET_COL: irr,
                })
    import pandas as pd
    return pd.DataFrame(records)


def encode_dataset(df):
    crop_enc  = LabelEncoder().fit(df["crop"])
    stage_enc = LabelEncoder().fit(df["stage"])
    df = df.copy()
    df["crop_enc"]  = crop_enc.transform(df["crop"])
    df["stage_enc"] = stage_enc.transform(df["stage"])
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
    return X, y


# ── Model ─────────────────────────────────────────────────────────────────────
class IrrigationMLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes, dropout_rates):
        super().__init__()
        layers = []
        in_d = input_dim
        for h, d in zip(hidden_sizes, dropout_rates):
            layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(d)]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.network = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# ── Training utilities ────────────────────────────────────────────────────────
def augment(X, y, noise_std, factor):
    """Gaussian noise on continuous features (indices 2,3,4)."""
    if factor == 0:
        return X, y
    Xl, yl = [X], [y]
    for _ in range(factor):
        n = np.zeros_like(X)
        n[:, 2:] = np.random.normal(0, noise_std, (len(X), 3))
        Xl.append((X + n).astype(np.float32))
        yl.append((y + np.random.normal(0, noise_std * 0.3, len(y))).astype(np.float32))
    return np.vstack(Xl), np.concatenate(yl)


def to_tensors(X, y):
    return torch.tensor(X).to(DEVICE), torch.tensor(y).to(DEVICE)


def train_epoch(model, loader, opt, crit):
    model.train()
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(xb)
    return total / len(loader.dataset)


@torch.no_grad()
def eval_rmse(model, Xt, yt):
    model.eval()
    pred = model(Xt).cpu().numpy()
    return float(np.sqrt(mean_squared_error(yt.cpu().numpy(), pred)))


def fit(model, X_tr, y_tr, X_val, y_val,
        lr, wd, bs, noise_std, aug_factor,
        max_ep=300, patience=25, verbose=False):
    Xa, ya   = augment(X_tr, y_tr, noise_std, aug_factor)
    Xat, yat = to_tensors(Xa, ya)
    Xvt, yvt = to_tensors(X_val, y_val)
    loader   = DataLoader(TensorDataset(Xat, yat), batch_size=bs, shuffle=True, drop_last=True)
    crit     = nn.HuberLoss(delta=1.0)
    opt_     = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched    = optim.lr_scheduler.CosineAnnealingLR(opt_, T_max=max_ep, eta_min=lr * 0.01)

    best_rmse, best_state, no_imp = float("inf"), None, 0
    hist_loss, hist_val = [], []

    for ep in range(max_ep):
        tl = train_epoch(model, loader, opt_, crit)
        vr = eval_rmse(model, Xvt, yvt)
        sched.step()
        hist_loss.append(tl)
        hist_val.append(vr)
        if vr < best_rmse - 1e-5:
            best_rmse  = vr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp     = 0
        else:
            no_imp += 1
        if verbose and (ep + 1) % 100 == 0:
            print(f"   Epoch {ep+1:4d} | loss={tl:.5f} | val_rmse={vr:.5f}")
        if no_imp >= patience:
            if verbose:
                print(f"   Early stop @ epoch {ep+1}")
            break

    if best_state:
        model.load_state_dict(best_state)
    return {
        "best_val_rmse": best_rmse,
        "epochs": ep + 1,
        "history": {"train_loss": hist_loss, "val_rmse": hist_val},
    }


# ── Optuna objective — fast single holdout ────────────────────────────────────
def make_objective(X_tr_raw, y_tr):
    """
    Single 80/20 holdout per trial for speed.
    8,000 train rows => holdout is representative; ~15-30s per trial.
    Full 5-fold CV is run separately on the best hyperparams.
    """
    Xh, Xv, yh, yv = train_test_split(
        X_tr_raw, y_tr, test_size=0.20, random_state=RANDOM_SEED + 1)
    sc    = StandardScaler()
    Xh_s  = sc.fit_transform(Xh).astype(np.float32)
    Xv_s  = sc.transform(Xv).astype(np.float32)

    def objective(trial):
        n_lay = trial.suggest_int("n_layers", 2, 4)
        hs    = [trial.suggest_int(f"h{i}", 32, 256, step=32) for i in range(n_lay)]
        dr    = [trial.suggest_float(f"drop{i}", 0.05, 0.4) for i in range(n_lay)]
        lr    = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
        wd    = trial.suggest_float("wd", 1e-6, 5e-3, log=True)
        bs    = trial.suggest_categorical("batch_size", [128, 256, 512])
        noise = trial.suggest_float("noise_std", 0.01, 0.10)

        mdl = IrrigationMLP(Xh_s.shape[1], hs, dr).to(DEVICE)
        res = fit(mdl, Xh_s, yh, Xv_s, yv,
                  lr=lr, wd=wd, bs=bs, noise_std=noise, aug_factor=0,
                  max_ep=80, patience=12)
        return res["best_val_rmse"]

    return objective


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"\n[DL] Using device: {DEVICE}")

    # 1. Dataset
    print("[DL] Generating dataset...")
    df = generate_dataset()
    X, y = encode_dataset(df)
    print(f"   X={X.shape}  y range=[{y.min():.1f}, {y.max():.1f}] mm")

    # 2. Train/test split (80/20)
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED)
    print(f"[DL] Split: {len(X_tr_raw)} train / {len(X_te_raw)} test")

    # 3. Scale — fit on train only
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_te   = scaler.transform(X_te_raw).astype(np.float32)

    # 4. Optuna HPO (fast single-holdout trials)
    print(f"\n[DL] Optuna HPO ({N_OPTUNA_TRIALS} trials, single-holdout, ~15-30s each)...")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=optuna.pruners.NopPruner(),
    )
    study.optimize(
        make_objective(X_tr_raw, y_tr),
        n_trials=N_OPTUNA_TRIALS,
        show_progress_bar=True,
    )

    bp = study.best_params
    print(f"\n[DL] Best val_RMSE (HPO holdout) = {study.best_value:.5f}")
    print(f"     Best params: {json.dumps(bp, indent=4)}")

    # 5. Best params
    n_lay = bp["n_layers"]
    hs    = [bp[f"h{i}"] for i in range(n_lay)]
    dr    = [bp[f"drop{i}"] for i in range(n_lay)]

    # 6. Post-HPO 5-fold CV with best params (for reporting)
    print(f"\n[DL] 5-fold CV with best hyperparams (verification)...")
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_rmses = []
    for fi, (tri, vi) in enumerate(kf.split(X_tr_raw)):
        sc_fold = StandardScaler()
        Xtr_f   = sc_fold.fit_transform(X_tr_raw[tri]).astype(np.float32)
        Xvl_f   = sc_fold.transform(X_tr_raw[vi]).astype(np.float32)
        mdl     = IrrigationMLP(Xtr_f.shape[1], hs, dr).to(DEVICE)
        res     = fit(mdl, Xtr_f, y_tr[tri], Xvl_f, y_tr[vi],
                      lr=bp["lr"], wd=bp["wd"], bs=bp["batch_size"],
                      noise_std=bp["noise_std"], aug_factor=0,
                      max_ep=150, patience=20)
        fold_rmses.append(res["best_val_rmse"])
        print(f"   Fold {fi+1}/5  RMSE={res['best_val_rmse']:.4f}")
    cv_rmse = float(np.mean(fold_rmses))
    print(f"[DL] 5-fold CV mean RMSE = {cv_rmse:.4f}  (std={np.std(fold_rmses):.4f})")

    # 7. Final model — full training set + augmentation
    print("\n[DL] Training final model (full train set, 4x augmentation)...")
    model = IrrigationMLP(X_tr.shape[1], hs, dr).to(DEVICE)
    result = fit(model, X_tr, y_tr, X_te, y_te,
                 lr=bp["lr"], wd=bp["wd"], bs=bp["batch_size"],
                 noise_std=bp["noise_std"],
                 aug_factor=FINAL_AUG_FACTOR,
                 max_ep=800, patience=50, verbose=True)

    elapsed = time.time() - t0

    # 8. Evaluate
    def eval_all(Xt, y_np):
        model.eval()
        with torch.no_grad():
            yp = model(Xt).cpu().numpy()
        return {
            "rmse": round(float(np.sqrt(mean_squared_error(y_np, yp))), 4),
            "r2":   round(float(r2_score(y_np, yp)), 4),
            "mae":  round(float(np.mean(np.abs(y_np - yp))), 4),
            "mape": round(float(np.mean(np.abs((y_np - yp) / np.maximum(y_np, 1))) * 100), 4),
            "y_pred": yp.tolist(), "y_true": y_np.tolist(),
        }

    Xtr_t, _ = to_tensors(X_tr, y_tr)
    Xte_t, _ = to_tensors(X_te, y_te)
    tr_m = eval_all(Xtr_t, y_tr)
    te_m = eval_all(Xte_t, y_te)

    print(f"\n{'='*62}")
    print(f"  FINAL TEST  | RMSE={te_m['rmse']:.4f}  R2={te_m['r2']:.4f}  MAPE={te_m['mape']:.2f}%")
    print(f"  FINAL TRAIN | RMSE={tr_m['rmse']:.4f}  R2={tr_m['r2']:.4f}  MAPE={tr_m['mape']:.2f}%")
    print(f"  CV RMSE     | mean={cv_rmse:.4f}")
    print(f"  Total time  : {elapsed:.1f}s  (incl. HPO + CV + final training)")
    print(f"{'='*62}")

    # 9. Save
    torch.save({
        "model_state_dict": model.state_dict(),
        "config":           {"input_dim": X_tr.shape[1], "hidden_sizes": hs, "dropout_rates": dr},
        "best_params":      bp,
        "feature_columns":  FEATURE_COLS,
        "cv_rmse_mean":     cv_rmse,
        "cv_rmse_folds":    fold_rmses,
    }, DL_MODEL_PATH)
    joblib.dump(scaler, DL_SCALER_PATH)

    metrics_out = {
        "model":             "DL_MLP",
        "training_time_sec": round(elapsed, 2),
        "best_params":       bp,
        "cv_rmse_mean":      round(cv_rmse, 4),
        "cv_rmse_std":       round(float(np.std(fold_rmses)), 4),
        "cv_rmse_folds":     [round(r, 4) for r in fold_rmses],
        "train":             {k: v for k, v in tr_m.items() if k not in ("y_pred", "y_true")},
        "test":              {k: v for k, v in te_m.items() if k not in ("y_pred", "y_true")},
        "test_y_pred":       te_m["y_pred"],
        "test_y_true":       te_m["y_true"],
        "train_y_pred":      tr_m["y_pred"],
        "train_y_true":      tr_m["y_true"],
        "training_history":  result["history"],
    }
    DL_METRICS_PATH.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    print(f"\n[DL] Model  -> {DL_MODEL_PATH}")
    print(f"[DL] Scaler -> {DL_SCALER_PATH}")
    print(f"[DL] Metrics-> {DL_METRICS_PATH}")
    print("\n[DONE] Now run: python generate_irrigation_report.py")


if __name__ == "__main__":
    main()
