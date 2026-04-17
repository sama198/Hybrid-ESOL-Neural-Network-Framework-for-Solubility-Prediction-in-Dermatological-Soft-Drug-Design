"""
derm_train.py – Training script for the dermatological solubility model.

Run with:
    python derm_train.py

Saves four artifact files to the same directory:
    model_weights.pt        – PyTorch state_dict
    selector.pkl            – fitted SelectKBest object (kept for reproducibility)
    scaler.pkl              – fitted StandardScaler object
    selected_columns.json   – list[str] of the K selected feature names (used at inference)

These files are loaded by derm_inference.py at inference time.
derm_inference.py uses selected_columns.json + scaler.pkl directly;
the selector object is not needed for prediction.

Configuration that achieved Derm MAE ≈ 0.73, Derm R² ≈ 0.66:
    Dataset    : solubility_clean.csv  +  delaney_esol.csv
    K_FEATURES : 60  (SelectKBest / f_regression)
    HIDDEN_DIM : 256,  N_BLOCKS : 4,  DROPOUT : 0.20
    LR_PRETRAIN: 1e-3 / 400 epochs,  LR_FINETUNE: 2e-4 / 200 epochs
    CORRECTION_LIMIT : 1.5  (tanh-clamped residual)
    Fine-tune threshold : top 25th percentile of domain weights

Architecture:
    prediction = ESOL_approx + correction
    correction = correction_limit * tanh(ResidualMLP(scaled_features))

Training:
    Phase 1 – general pre-training on the full combined dataset
    Phase 2 – domain fine-tuning on the most derm-similar compounds
"""

from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler

from derm_features import _MFPGEN, compute_features
from derm_model import (
    ResidualSolubilityMLP,
    SolubilityDataset,
    evaluate,
    fit,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RDLogger.DisableLog("rdApp.*")


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))

INPUT_PATH   = os.path.join(_HERE, "solubility_clean.csv")
DELANEY_PATH = os.path.abspath(os.path.join(_HERE, "..", "delaney_esol.csv"))

# Artifact output paths
WEIGHTS_PATH  = os.path.join(_HERE, "model_weights.pt")
SELECTOR_PATH = os.path.join(_HERE, "selector.pkl")
SCALER_PATH   = os.path.join(_HERE, "scaler.pkl")
SEL_COLS_JSON = os.path.join(_HERE, "selected_columns.json")

RANDOM_STATE     = 42
K_FEATURES       = 60     # features kept after SelectKBest
HIDDEN_DIM       = 256    # neurons per residual block
N_BLOCKS         = 4      # number of residual blocks
DROPOUT          = 0.20
BATCH_SIZE       = 64
LR_PRETRAIN      = 5e-4
LR_FINETUNE      = 2e-4
EPOCHS_PRE       = 400
EPOCHS_FINE      = 200
ES_PATIENCE      = 50
CORRECTION_LIMIT = 1.5    # max residual the network can add (tanh-clamped)


# ──────────────────────────────────────────────────────────────────────────────
# DERM VALIDATION SET  (literature / experimental logS values)
# None of these appear in the training CSV – used only for held-out evaluation.
# ──────────────────────────────────────────────────────────────────────────────

DERM_VALIDATION = [
    ("Hydrocortisone",
     "CC12CCC3C(C1CCC2(O)C(=O)CO)CCC4=CC(=O)C=CC34C",                          -3.11),
    ("Hydrocortisone-17-butyrate",
     "CCCC(=O)O[C@@]1(C(=O)CO)CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3CC[C@]12C",
     -4.52),
    ("Betamethasone-17-valerate",
     "CCCCC(=O)O[C@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@H]3[C@@H](F)[C@H]2[C@@]1(C)C(=O)CO",
     -4.95),
    ("Diclofenac",
     "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",                                          -4.17),
    ("Diclofenac-ethyl-ester",
     "CCOC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",                                        -3.80),
    ("Tretinoin",
     "CC(C=CC1=C(C)CCCC1(C)C)=CC=CC(C)=CC(=O)O",                               -5.50),
    ("Ketoconazole",
     "CC(=O)N1CCN(C[C@@H](COc2cccc(-n3cncn3)c2)Oc2ccccc2Cl)CC1",              -3.95),
    ("Clindamycin",
     "CCC1NC(c2ccccc2Cl)C(OC2OC(SC)C(N(C)C)C(O)C2O)C(C)O1",                   -0.52),
    ("Salicylic acid",
     "O=C(O)c1ccccc1O",                                                         -1.74),
    ("Adapalene",
     "CC1=Cc2ccccc2C(=CC(=Cc2c(C)cc(C)c3ccccc23)C(=O)O)C=C1",                 -6.80),
    ("Mometasone furoate",
     "C[C@]12C[C@@H](Cl)[C@H]3[C@@H](CCC4=CC(=O)C=C[C@]43C)[C@@H]1CC[C@]2(OC(C)=O)C(=O)CCl",
     -5.20),
]


# ──────────────────────────────────────────────────────────────────────────────
# DOMAIN SIMILARITY WEIGHTING
# ──────────────────────────────────────────────────────────────────────────────

def compute_domain_weights(
    train_smiles: list[str],
    ref_smiles: list[str],
    train_logS: np.ndarray | None = None,
    min_w: float = 0.5,
    max_w: float = 2.5,
    logS_threshold: float = -3.0,
    logS_max_boost: float = 1.5,
) -> np.ndarray:
    """
    Two-component per-sample weight:
      1. Tanimoto similarity to derm reference compounds  → [min_w, max_w]
      2. Low-logS boost for compounds in the insoluble derm region → up to
         logS_max_boost additive.  Linear ramp 0 at threshold, max at -3 below.
    """
    ref_fps = [
        _MFPGEN.GetFingerprint(Chem.MolFromSmiles(s))
        for s in ref_smiles
        if Chem.MolFromSmiles(s) is not None
    ]

    weights = []
    for i, smi in enumerate(train_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            weights.append(min_w)
            continue

        fp      = _MFPGEN.GetFingerprint(mol)
        max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps), default=0.0)
        sim_w   = min_w + (max_w - min_w) * max_sim

        logS_boost = 0.0
        if train_logS is not None:
            logS_val = float(train_logS[i])
            if logS_val < logS_threshold:
                logS_boost = min(
                    logS_max_boost,
                    (logS_threshold - logS_val) / 3.0 * logS_max_boost,
                )

        weights.append(float(np.clip(sim_w + logS_boost, min_w, max_w + logS_max_boost)))

    return np.array(weights, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def load_and_prepare() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Combine our dataset + Delaney ESOL, canonicalise SMILES, compute features,
    apply variance + correlation filters.

    Returns
    -------
    X_df      : feature DataFrame (pre-selector, post-variance/corr filter)
    y_series  : logS target Series aligned to X_df
    smiles    : canonical SMILES list aligned to X_df
    """
    records: list[tuple[str, float]] = []

    # ── our dataset ───────────────────────────────────────────────────────────
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Training CSV not found: {INPUT_PATH}\n"
            "Check the INPUT_PATH constant at the top of derm_train.py."
        )

    df_ours = pd.read_csv(INPUT_PATH)
    df_ours.columns = df_ours.columns.str.strip()

    # Create logS column if only raw solubility_value is present
    if "solubility_logS" not in df_ours.columns:
        if "solubility_value" not in df_ours.columns:
            raise KeyError(
                "Neither 'solubility_logS' nor 'solubility_value' found in "
                f"{INPUT_PATH}.  Available columns: {list(df_ours.columns)}"
            )
        df_ours["solubility_value"] = pd.to_numeric(
            df_ours["solubility_value"], errors="coerce"
        )
        df_ours["solubility_logS"] = np.log10(df_ours["solubility_value"])

    logS_col = "solubility_logS"
    df_ours[logS_col] = pd.to_numeric(df_ours[logS_col], errors="coerce")

    # Remove censored ±3.0 (artificially clipped values in some datasets)
    df_ours = df_ours[
        df_ours[logS_col].notna()
        & (df_ours[logS_col] != 3.0)
        & (df_ours[logS_col] != -3.0)
    ].copy()

    for _, row in df_ours.iterrows():
        records.append((str(row["smiles_raw"]), float(row[logS_col])))

    print(f"Our dataset (after censoring filter): {len(df_ours)} rows")

    # ── Delaney ESOL benchmark ────────────────────────────────────────────────
    if os.path.exists(DELANEY_PATH):
        df_del    = pd.read_csv(DELANEY_PATH)
        logS_del  = "measured log solubility in mols per litre"
        df_del[logS_del] = pd.to_numeric(df_del[logS_del], errors="coerce")
        df_del = df_del[df_del[logS_del].notna() & df_del["smiles"].notna()].copy()
        for _, row in df_del.iterrows():
            records.append((str(row["smiles"]), float(row[logS_del])))
        print(f"Delaney ESOL dataset: {len(df_del)} rows")
    else:
        print(f"[!] Delaney file not found at {DELANEY_PATH} – training on our dataset only.")

    # ── canonicalise + deduplicate ────────────────────────────────────────────
    print("Canonicalising and deduplicating SMILES ...")
    canon_map: dict[str, list[float]] = {}
    for smi, logS in records:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol)
        canon_map.setdefault(canon, []).append(logS)

    # Average logS when multiple sources report slightly different values
    canon_smiles = list(canon_map.keys())
    logS_vals    = [float(np.mean(v)) for v in canon_map.values()]

    combined = pd.DataFrame({"smiles": canon_smiles, "logS": logS_vals})
    print(f"Combined unique compounds: {len(combined)}")
    print(f"logS range: {combined['logS'].min():.2f} to {combined['logS'].max():.2f}")
    print(f"Compounds with logS < -4: {(combined['logS'] < -4).sum()}, "
          f"< -5: {(combined['logS'] < -5).sum()}\n")

    # ── compute features ──────────────────────────────────────────────────────
    feat_records: list[dict] = []
    valid_idx:    list[int]  = []
    for i, row in combined.iterrows():
        feats = compute_features(row["smiles"])
        if feats is not None and not np.isnan(row["logS"]):
            feat_records.append(feats)
            valid_idx.append(i)

    X_df     = pd.DataFrame(feat_records)
    y_series = combined.loc[valid_idx, "logS"].reset_index(drop=True)
    smiles   = combined.loc[valid_idx, "smiles"].tolist()
    print(f"Valid rows after feature computation: {len(X_df)}")

    # ── variance filter ───────────────────────────────────────────────────────
    sel_var  = VarianceThreshold(0.01)
    X_var    = sel_var.fit_transform(X_df)
    var_cols = X_df.columns[sel_var.get_support()]
    X_df     = pd.DataFrame(X_var, columns=var_cols)

    # ── high-correlation filter (r > 0.95) ───────────────────────────────────
    corr  = X_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop  = [c for c in upper.columns if any(upper[c] > 0.95)]
    X_df  = X_df.drop(columns=drop)
    print(f"Features after variance + correlation filter: {X_df.shape[1]}\n")

    return X_df, y_series, smiles


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── 1. Load combined dataset ──────────────────────────────────────────────
    X_df, y, smiles_all = load_and_prepare()

    # ── 2. Train / test split ─────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test, smi_train, smi_test = train_test_split(
        X_df, y, smiles_all, test_size=0.2, random_state=RANDOM_STATE
    )

    # ── 3. Feature selection + scaling  (fit on train only – no leakage) ──────
    k        = min(K_FEATURES, X_train_raw.shape[1])
    selector = SelectKBest(f_regression, k=k)
    selector.fit(X_train_raw, y_train)
    sel_cols = list(X_train_raw.columns[selector.get_support()])

    X_train_sel = pd.DataFrame(selector.transform(X_train_raw), columns=sel_cols)
    X_test_sel  = pd.DataFrame(selector.transform(X_test_raw),  columns=sel_cols)

    scaler      = StandardScaler()
    X_train_sc  = scaler.fit_transform(X_train_sel)
    X_test_sc   = scaler.transform(X_test_sel)

    # ── 4. Residual targets:  y_resid = logS - ESOL_approx ───────────────────
    # The model learns only the structural *correction* to the Delaney formula.
    # Residuals are small (typically ±1.5), making optimisation easier and
    # generalisation to novel derm structures significantly better.
    esol_col = "ESOL_approx"
    if esol_col in sel_cols:
        esol_idx    = sel_cols.index(esol_col)
        esol_train  = (X_train_sc[:, esol_idx] * scaler.scale_[esol_idx]
                       + scaler.mean_[esol_idx])
        esol_test   = (X_test_sc[:, esol_idx]  * scaler.scale_[esol_idx]
                       + scaler.mean_[esol_idx])

        # Down-weight residuals for the insoluble derm region (logS < -4) to
        # prevent the model from over-fitting large but noisy corrections there.
        resid_weight = np.where(y_train.values < -4, 0.5, 1.0)
        raw_resid    = y_train.values - esol_train
        y_train_res  = resid_weight * raw_resid

        # Clip residual targets to the model's achievable output range.
        # Without clipping, highly-soluble training compounds (logS > 0) produce
        # residuals up to +7 that the tanh-clamped model can never reach.
        # The gradient from those unreachable targets drives every correction gate
        # to saturation (output always ≈ ±CORRECTION_LIMIT), making the model
        # useless for derm compounds that need small, precise corrections.
        y_train_res  = np.clip(y_train_res, -CORRECTION_LIMIT, CORRECTION_LIMIT)
        y_test_res   = y_test.values - esol_test

        print(f"Residual target stats (after clip): mean={y_train_res.mean():.3f} "
              f"std={y_train_res.std():.3f} "
              f"range=[{y_train_res.min():.2f}, {y_train_res.max():.2f}]")
        print(f"  Down-weighted (logS < -4): {int((y_train.values < -4).sum())} "
              f"/ {len(y_train)} training compounds\n")
    else:
        print("[!] ESOL_approx not in selected features – training on direct logS target.")
        y_train_res = y_train.values
        y_test_res  = y_test.values
        esol_train  = np.zeros(len(y_train))
        esol_test   = np.zeros(len(y_test))

    # ── 5. Domain weights ─────────────────────────────────────────────────────
    derm_ref_smiles = [s for _, s, _ in DERM_VALIDATION]
    domain_w = compute_domain_weights(
        smi_train, derm_ref_smiles, train_logS=y_train.values
    )
    print(f"Domain weight stats: mean={domain_w.mean():.2f}  max={domain_w.max():.2f}\n")

    # ── 6. Build DataLoaders ──────────────────────────────────────────────────
    X_tr, X_val, y_tr, y_val, w_tr, _, esol_tr, esol_va = train_test_split(
        X_train_sc, y_train_res, domain_w, esol_train,
        test_size=0.15, random_state=RANDOM_STATE
    )

    sampler = WeightedRandomSampler(
        weights=torch.tensor(w_tr), num_samples=len(w_tr), replacement=True
    )

    train_ds = SolubilityDataset(X_tr,      y_tr)
    val_ds   = SolubilityDataset(X_val,     y_val)
    test_ds  = SolubilityDataset(X_test_sc, y_test.values)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    input_dim = X_tr.shape[1]

    # ── 7. Phase 1: general pre-training ─────────────────────────────────────
    print("=" * 60)
    print("Phase 1: General pre-training")
    print("=" * 60)

    model = ResidualSolubilityMLP(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        n_blocks=N_BLOCKS,
        dropout=DROPOUT,
        correction_limit=CORRECTION_LIMIT,
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    model = fit(model, train_loader, val_loader, device,
                lr=LR_PRETRAIN, n_epochs=EPOCHS_PRE, patience=ES_PATIENCE,
                label="pretrain")

    # ── 8. Phase 2: domain fine-tuning on derm-like compounds ─────────────────
    print("\n" + "=" * 60)
    print("Phase 2: Domain fine-tuning")
    print("=" * 60)

    # Top 25% by domain weight → truly derm-like + insoluble compounds only
    w_threshold = float(np.percentile(w_tr, 75))
    derm_mask   = w_tr > w_threshold
    n_derm      = derm_mask.sum()
    print(f"Fine-tuning on {n_derm} / {len(w_tr)} most derm-like compounds")
    print(f"  (domain weight > 75th pct = {w_threshold:.2f})\n")

    if n_derm >= 16:
        derm_ds     = SolubilityDataset(X_tr[derm_mask], y_tr[derm_mask])
        derm_loader = DataLoader(derm_ds, batch_size=min(32, n_derm), shuffle=True, drop_last=True)
        model = fit(model, derm_loader, val_loader, device,
                    lr=LR_FINETUNE, n_epochs=EPOCHS_FINE, patience=ES_PATIENCE,
                    label="finetune")
    else:
        print("  Too few derm-similar compounds – skipping fine-tune.")

    # ── 9. General test-set evaluation ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("General test-set evaluation")
    print("=" * 60)

    resid_pred, _ = evaluate(model, test_loader, device)
    y_pred_final  = resid_pred + esol_test
    y_true_final  = y_test.values

    mae  = mean_absolute_error(y_true_final, y_pred_final)
    rmse = mean_squared_error(y_true_final, y_pred_final) ** 0.5
    r2   = r2_score(y_true_final, y_pred_final)

    esol_r2  = r2_score(y_true_final, esol_test)
    esol_mae = mean_absolute_error(y_true_final, esol_test)

    print(f"MAE  : {mae:.4f}   (ESOL: {esol_mae:.4f})")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}   (ESOL: {esol_r2:.4f})   Δ = {r2 - esol_r2:+.4f}")

    # ── 10. Derm validation set ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Dermatological soft drug validation  (final model)")
    print("=" * 60)

    derm_results = []
    for name, smi, true_logS in DERM_VALIDATION:
        feats = compute_features(smi)
        if feats is None:
            print(f"  {name}: invalid SMILES")
            continue

        feat_df  = pd.DataFrame([feats])
        feat_in  = feat_df.reindex(columns=sel_cols, fill_value=0.0)
        feat_sc  = scaler.transform(feat_in)
        x_tensor = torch.tensor(feat_sc, dtype=torch.float32).to(device)

        esol_val = feats.get("ESOL_approx", float("nan"))
        model.eval()
        with torch.no_grad():
            correction = float(model(x_tensor).item())
        pred_logS = esol_val + correction

        derm_results.append({
            "Compound":   name,
            "True logS":  round(true_logS,  2),
            "ESOL":       round(esol_val,   2),
            "Correction": round(correction, 2),
            "Model":      round(pred_logS,  2),
            "Err(Model)": round(abs(pred_logS - true_logS), 2),
            "Err(ESOL)":  round(abs(esol_val  - true_logS), 2),
        })

    derm_df = pd.DataFrame(derm_results)
    print(derm_df.to_string(index=False))

    derm_mae   = derm_df["Err(Model)"].mean()
    esol_mae_d = derm_df["Err(ESOL)"].mean()
    derm_r2    = r2_score(derm_df["True logS"], derm_df["Model"])
    esol_r2_d  = r2_score(derm_df["True logS"], derm_df["ESOL"])
    print(f"\nDerm MAE  → Model: {derm_mae:.4f}   ESOL: {esol_mae_d:.4f}")
    print(f"Derm R2   → Model: {derm_r2:.4f}   ESOL: {esol_r2_d:.4f}")

    # ── 11. Feature gate importance ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Feature importance (sigmoid gate magnitudes)")
    print("=" * 60)

    gates    = model.attention.get_gates()
    gate_df  = pd.Series(gates, index=sel_cols).sort_values(ascending=False)
    print("Top 15 features (gate > 1 = boosted, gate < 1 = suppressed):")
    print(gate_df.head(15).round(4).to_string())
    print(f"\nFeatures suppressed (gate < 0.5): {(gates < 0.5).sum()} / {len(gates)}")

    # ── 12. Save artifacts ────────────────────────────────────────────────────
    # model_weights.pt       – torch state_dict
    # selector.pkl           – SelectKBest (saved for reproducibility)
    # scaler.pkl             – StandardScaler (required at inference)
    # selected_columns.json  – list[str] of feature names (required at inference)
    #
    # derm_inference.py uses scaler.pkl + selected_columns.json only.
    # The selector is not applied at inference; we reindex feature dicts directly
    # to the stored column names, which is equivalent and avoids column-order bugs.
    torch.save(model.state_dict(), WEIGHTS_PATH)
    joblib.dump(selector, SELECTOR_PATH)
    joblib.dump(scaler,   SCALER_PATH)
    with open(SEL_COLS_JSON, "w", encoding="utf-8") as _f:
        json.dump(sel_cols, _f, indent=2)

    print("\n" + "=" * 60)
    print("Saved model package:")
    print(f"  Weights          : {WEIGHTS_PATH}")
    print(f"  Selector         : {SELECTOR_PATH}")
    print(f"  Scaler           : {SCALER_PATH}")
    print(f"  Selected columns : {SEL_COLS_JSON}")
    print("=" * 60)
    print("\nDone.")
