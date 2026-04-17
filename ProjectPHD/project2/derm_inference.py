"""
derm_inference.py – Reusable inference API for the derm solubility pipeline.

Public API
----------
predict_logS(smiles)
    SMILES → features → model → logS → scoring → dict

screen_batch(smiles_list)
    list of SMILES → list of dicts  (skips invalids, never raises)

screen_df(df, smiles_col, name_col)
    DataFrame → ranked DataFrame  (drop-in for the old pipeline)

The module loads model artifacts lazily on first call and caches them in a
process-level singleton (_predictor).  Safe for repeated calls, importable
from a web app or API without any side effects at import time.

Artifact resolution order (preferred → legacy fallback):
    model_weights.pt       → derm_model_weights.pth
    scaler.pkl             → derm_scaler.pkl
    selected_columns.json  → derm_selected_columns.pkl

Output schema (predict_logS)
-----------------------------
{
    "smiles":          str,    # canonical SMILES
    "predicted_logS":  float,  # ESOL_approx + neural correction
    "esol_approx":     float,  # physics-based Delaney anchor
    "correction":      float,  # bounded neural residual  ∈ [-1.5, +1.5]
    "soft_drug_score": float,  # dermatological desirability  ∈ [0, 1]
    "interpretation":  str,    # one-line verdict
    "detail":          str,    # full multi-sentence interpretation
    "LogP":            float,
    "TPSA":            float,
    "MolWt":           float,
    "HBD":             int,
}
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

from derm_features import compute_features
from derm_model import ResidualSolubilityMLP
from derm_scoring import (
    interpret_soft_drug_result,
    short_interpretation,
    soft_drug_score,
)

RDLogger.DisableLog("rdApp.*")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  –  must match derm_train.py exactly
# ──────────────────────────────────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))

# Preferred artifact names (produced by current derm_train.py)
_WEIGHTS_NEW  = os.path.join(_HERE, "model_weights.pt")
_SCALER_NEW   = os.path.join(_HERE, "scaler.pkl")
_COLS_JSON    = os.path.join(_HERE, "selected_columns.json")

# Legacy fallback names (artifacts from earlier runs)
_WEIGHTS_OLD  = os.path.join(_HERE, "derm_model_weights.pth")
_SCALER_OLD   = os.path.join(_HERE, "derm_scaler.pkl")
_COLS_PKL_OLD = os.path.join(_HERE, "derm_selected_columns.pkl")

# Model hyperparameters – must match the training config that gave
# Derm MAE ≈ 0.73 / Derm R² ≈ 0.66
_HIDDEN_DIM       = 256
_N_BLOCKS         = 4
_DROPOUT          = 0.20
_CORRECTION_LIMIT = 1.5


# ──────────────────────────────────────────────────────────────────────────────
# ARTIFACT HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _resolve(preferred: str, fallback: str, label: str) -> str:
    """Return the first path that exists; raise FileNotFoundError otherwise."""
    if os.path.exists(preferred):
        return preferred
    if fallback and os.path.exists(fallback):
        print(f"  [info] Using legacy artifact for {label}: {fallback}")
        return fallback
    raise FileNotFoundError(
        f"Missing {label}.\n"
        f"  Looked for : {preferred}\n"
        f"  Fallback   : {fallback}\n"
        "Run derm_train.py to generate all required artifacts."
    )


def _load_selected_columns() -> list[str]:
    """Load feature names from JSON (preferred) or pkl (legacy)."""
    json_path = _COLS_JSON
    pkl_path  = _COLS_PKL_OLD

    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as f:
            return json.load(f)

    if os.path.exists(pkl_path):
        print(f"  [info] Using legacy selected_columns from {pkl_path}")
        return joblib.load(pkl_path)

    raise FileNotFoundError(
        "Missing selected_columns artifact.\n"
        f"  Looked for : {json_path}\n"
        f"  Fallback   : {pkl_path}\n"
        "Run derm_train.py to generate all required artifacts."
    )


# ──────────────────────────────────────────────────────────────────────────────
# PREDICTOR CLASS  (process-level singleton)
# ──────────────────────────────────────────────────────────────────────────────

class _DermPredictor:
    """
    Lazy-loading inference engine.

    All artifacts are loaded on the first call to predict() and cached for the
    lifetime of the process.  Import this module as early as you like – no I/O
    happens until you actually call predict().
    """

    def __init__(self) -> None:
        self._model:    ResidualSolubilityMLP | None = None
        self._scaler:   Any                          = None
        self._sel_cols: list[str]                    = []
        self._loaded = False

    # ── loading ───────────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load model, scaler and column list from disk. Called once."""
        sel_cols = _load_selected_columns()
        input_dim = len(sel_cols)

        weights_path = _resolve(_WEIGHTS_NEW, _WEIGHTS_OLD, "model weights")
        scaler_path  = _resolve(_SCALER_NEW,  _SCALER_OLD,  "scaler")

        scaler = joblib.load(scaler_path)

        model = ResidualSolubilityMLP(
            input_dim=input_dim,
            hidden_dim=_HIDDEN_DIM,
            n_blocks=_N_BLOCKS,
            dropout=_DROPOUT,
            correction_limit=_CORRECTION_LIMIT,
        )
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        self._model    = model
        self._scaler   = scaler
        self._sel_cols = sel_cols
        self._loaded   = True

        print(
            f"[derm_inference] Loaded model  "
            f"({input_dim} features, {_N_BLOCKS} blocks, "
            f"correction_limit={_CORRECTION_LIMIT})"
        )

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._load()

    # ── core prediction ───────────────────────────────────────────────────────

    def predict(self, smiles: str) -> dict | None:
        """
        Full pipeline for one molecule.

        Parameters
        ----------
        smiles : SMILES string (raw or canonical)

        Returns
        -------
        dict with keys:
            smiles, predicted_logS, esol_approx, correction,
            soft_drug_score, interpretation, detail,
            LogP, TPSA, MolWt, HBD
        or None if the SMILES is invalid or features cannot be computed.
        """
        self._ensure_loaded()

        # 1. Canonicalise (also validates the SMILES)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        canon = Chem.MolToSmiles(mol)

        # 2. Compute all RDKit features
        feats = compute_features(canon)
        if feats is None:
            return None

        # 3. Align features to the exact column set used during training.
        #    Any column the selector chose but missing here gets 0.0.
        #    This is equivalent to selector.transform() but column-order-safe.
        feat_df  = pd.DataFrame([feats])
        feat_in  = feat_df.reindex(columns=self._sel_cols, fill_value=0.0)

        # 4. Scale with the training scaler
        feat_sc  = self._scaler.transform(feat_in)          # (1, K)

        # 5. Forward pass → bounded neural correction
        x_tensor = torch.tensor(feat_sc, dtype=torch.float32)
        with torch.no_grad():
            correction = float(self._model(x_tensor).item())
        correction = float(np.clip(correction, -1.0, 1.0))

        # 6. Residual prediction:  logS = ESOL_approx + correction
        esol_approx    = feats.get("ESOL_approx", float("nan"))
        predicted_logS = esol_approx + correction

        # 7. Dermatological scoring
        score_result = soft_drug_score(canon, predicted_logS)
        if score_result is None:
            return None

        return {
            "smiles":          canon,
            "predicted_logS":  round(predicted_logS, 3),
            "esol_approx":     round(esol_approx,    3),
            "correction":      round(correction,     3),
            "soft_drug_score": score_result["final_score"],
            "interpretation":  short_interpretation(score_result),
            "detail":          interpret_soft_drug_result(score_result),
            "LogP":            round(score_result["LogP"],  3),
            "TPSA":            round(score_result["TPSA"],  2),
            "MolWt":           round(score_result["MolWt"], 2),
            "HBD":             score_result["HBD"],
            # sub-scores for transparency
            "sol_score":       score_result["sol_score"],
            "logp_score":      score_result["logp_score"],
            "tpsa_score":      score_result["tpsa_score"],
            "mw_score":        score_result["mw_score"],
            "hbd_score":       score_result["hbd_score"],
        }


# Module-level singleton – shared across all callers in this process
_predictor = _DermPredictor()


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ──────────────────────────────────────────────────────────────────────────────

def predict_logS(smiles: str) -> dict | None:
    """
    End-to-end prediction for a single SMILES string.

    SMILES → RDKit features → scaler → PyTorch model
          → logS (ESOL + correction) → soft-drug score → interpretation

    Parameters
    ----------
    smiles : str
        SMILES string of the candidate molecule.

    Returns
    -------
    dict or None
        None is returned for invalid SMILES or failed feature computation.

    Example
    -------
    >>> from derm_inference import predict_logS
    >>> result = predict_logS("O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl")
    >>> print(result["predicted_logS"], result["soft_drug_score"])
    """
    return _predictor.predict(smiles)


def screen_batch(smiles_list: list[str]) -> list[dict]:
    """
    Run predict_logS on every SMILES in the list.

    Invalid or failed molecules are silently skipped.
    Results are returned in descending soft_drug_score order.

    Parameters
    ----------
    smiles_list : list[str]

    Returns
    -------
    list[dict]  – each element has the same keys as predict_logS()
    """
    results = []
    for smi in smiles_list:
        r = _predictor.predict(smi)
        if r is not None:
            results.append(r)
    results.sort(key=lambda x: x["soft_drug_score"], reverse=True)
    return results


def screen_df(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    name_col:   str = "compound_name",
) -> pd.DataFrame:
    """
    Screen a DataFrame of candidates and return a ranked results DataFrame.

    Parameters
    ----------
    df         : input DataFrame; must contain smiles_col.
    smiles_col : column holding SMILES strings.
    name_col   : optional column holding compound names (kept in output if present).

    Returns
    -------
    pd.DataFrame sorted by soft_drug_score descending, index reset.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    if smiles_col not in df.columns:
        raise KeyError(
            f"Column '{smiles_col}' not found in DataFrame.  "
            f"Available: {list(df.columns)}"
        )

    has_name = name_col in df.columns
    rows = []

    for _, row in df.iterrows():
        smi  = str(row[smiles_col]).strip()
        name = str(row[name_col]).strip() if has_name else smi

        result = _predictor.predict(smi)
        if result is None:
            continue
        result["compound_name"] = name
        rows.append(result)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    # Put compound_name first if present
    cols = ["compound_name"] + [c for c in out.columns if c != "compound_name"]
    return out[cols].sort_values("soft_drug_score", ascending=False).reset_index(drop=True)
