"""
derm_scoring.py – Dermatological soft-drug desirability scoring.

Exports:
    soft_drug_score(smiles, predicted_logS)  -> dict | None
    short_interpretation(result)             -> str
    interpret_soft_drug_result(result)       -> str

Scoring weights:
    0.35  solubility (derm-friendly window -5.5 to -2.5 logS)
    0.25  lipophilicity (LogP 2.5 – 5.5 for topical retention)
    0.15  polarity (TPSA 20 – 90 Å²)
    0.15  molecular weight (≤350 ideal, ≤500 acceptable)
    0.10  H-bond donors (≤1 ideal, ≤2 acceptable)

Imported by: derm_train.py, derm_pipeline.py
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


# ──────────────────────────────────────────────────────────────────────────────
# DESIRABILITY PRIMITIVES
# ──────────────────────────────────────────────────────────────────────────────

def _clipped_linear(x: float, low_bad: float, low_good: float,
                    high_good: float, high_bad: float) -> float:
    """
    Trapezoidal desirability:  0 outside [low_bad, high_bad],
    1 inside [low_good, high_good], linear ramps between.
    """
    if x <= low_bad:
        return 0.0
    if x < low_good:
        return (x - low_bad) / (low_good - low_bad)
    if x <= high_good:
        return 1.0
    if x < high_bad:
        return (high_bad - x) / (high_bad - high_good)
    return 0.0


def _decreasing(x: float, good: float, bad: float) -> float:
    """1 at x ≤ good, 0 at x ≥ bad, linear ramp between."""
    if x <= good:
        return 1.0
    if x >= bad:
        return 0.0
    return (bad - x) / (bad - good)


# ──────────────────────────────────────────────────────────────────────────────
# PROPERTY COMPUTATION
# ──────────────────────────────────────────────────────────────────────────────

def _basic_props(smiles: str) -> dict | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MolWt":     Descriptors.MolWt(mol),
        "LogP":      Descriptors.MolLogP(mol),
        "TPSA":      Descriptors.TPSA(mol),
        "HBD":       rdMolDescriptors.CalcNumHBD(mol),
        "HBA":       rdMolDescriptors.CalcNumHBA(mol),
        "RotBonds":  rdMolDescriptors.CalcNumRotatableBonds(mol),
    }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN SCORING FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def soft_drug_score(smiles: str, predicted_logS: float) -> dict | None:
    """
    Compute a dermatological soft-drug desirability score in [0, 1].

    Parameters
    ----------
    smiles        : SMILES string of the candidate molecule
    predicted_logS: logS predicted by the model (log10 mol/L)

    Returns
    -------
    dict with all sub-scores and final_score, or None for invalid SMILES.
    """
    props = _basic_props(smiles)
    if props is None:
        return None

    # 1) Solubility – derm drugs need the -5.5 to -2.5 window.
    #    Too soluble: poor local retention.  Too insoluble: formulation trouble.
    sol_score = _clipped_linear(predicted_logS,
                                low_bad=-7.5,  low_good=-5.5,
                                high_good=-2.5, high_bad=-1.0)

    # 2) Lipophilicity – moderate-high LogP favors skin partitioning.
    logp_score = _clipped_linear(props["LogP"],
                                 low_bad=1.0,  low_good=2.5,
                                 high_good=5.5, high_bad=7.0)

    # 3) Polarity – moderate TPSA permits dermal permeation.
    tpsa_score = _clipped_linear(props["TPSA"],
                                 low_bad=5.0,  low_good=20.0,
                                 high_good=90.0, high_bad=120.0)

    # 4) Molecular weight – lighter compounds penetrate more easily.
    mw_score = _decreasing(props["MolWt"], good=350.0, bad=650.0)

    # 5) H-bond donors – few donors reduce aqueous partitioning penalty.
    hbd_score = _decreasing(props["HBD"], good=1.0, bad=4.0)

    final_score = (
        0.35 * sol_score
        + 0.25 * logp_score
        + 0.15 * tpsa_score
        + 0.15 * mw_score
        + 0.10 * hbd_score
    )

    return {
        "predicted_logS": predicted_logS,
        "MolWt":          props["MolWt"],
        "LogP":           props["LogP"],
        "TPSA":           props["TPSA"],
        "HBD":            props["HBD"],
        "HBA":            props["HBA"],
        "RotBonds":       props["RotBonds"],
        "sol_score":      round(sol_score,  4),
        "logp_score":     round(logp_score, 4),
        "tpsa_score":     round(tpsa_score, 4),
        "mw_score":       round(mw_score,   4),
        "hbd_score":      round(hbd_score,  4),
        "final_score":    round(final_score, 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# INTERPRETATION HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def short_interpretation(result: dict | None) -> str:
    """One-line verdict: label + two key property tags."""
    if result is None:
        return "Invalid molecule"

    score = result["final_score"]
    logS  = result["predicted_logS"]
    logP  = result["LogP"]

    if score >= 0.90:
        label = "Excellent derm candidate"
    elif score >= 0.75:
        label = "Good derm candidate"
    elif score >= 0.60:
        label = "Moderate candidate"
    else:
        label = "Poor derm candidate"

    sol = ("optimal solubility"  if -5.5 <= logS <= -2.5
           else "very low solubility" if logS < -5.5
           else "high solubility")

    lip = ("high lipophilicity"     if logP > 5.5
           else "low lipophilicity"  if logP < 2.5
           else "balanced lipophilicity")

    return f"{label} ({sol}, {lip})"


def interpret_soft_drug_result(result: dict | None) -> str:
    """Multi-sentence narrative interpretation for each property dimension."""
    if result is None:
        return "Invalid molecule."

    score = result["final_score"]
    logS  = result["predicted_logS"]
    logP  = result["LogP"]
    tpsa  = result["TPSA"]
    mw    = result["MolWt"]
    hbd   = result["HBD"]

    if score >= 0.90:
        level = "Excellent dermatological candidate"
    elif score >= 0.75:
        level = "Good dermatological candidate"
    elif score >= 0.60:
        level = "Moderate candidate"
    else:
        level = "Low-priority candidate"

    sol_text = (
        "favorable solubility window for dermal retention and formulation balance"
        if -5.5 <= logS <= -2.5
        else "very low solubility — local retention is favorable but formulation may be challenging"
        if logS < -5.5
        else "relatively high solubility for the intended dermal profile"
    )

    logp_text = (
        "well-positioned lipophilicity for skin partitioning"
        if 2.5 <= logP <= 5.5
        else "somewhat low lipophilicity for a topical retention strategy"
        if logP < 2.5
        else "high lipophilicity — good retention but verify formulation compatibility"
    )

    tpsa_text = (
        "acceptable polarity for dermal permeation"
        if 20 <= tpsa <= 90
        else "low polarity, potentially favorable for crossing lipid barriers"
        if tpsa < 20
        else "high polarity, which may limit dermal permeation"
    )

    mw_text = (
        "molecular weight is favorable"         if mw <= 350
        else "molecular weight is still reasonable" if mw <= 500
        else "molecular weight may be a limitation"
    )

    hbd_text = (
        "hydrogen-bond donation is favorable"          if hbd <= 1
        else "hydrogen-bond donation is acceptable"     if hbd <= 2
        else "hydrogen-bond donation may penalize permeation"
    )

    return (
        f"{level}: {sol_text}; {logp_text}; "
        f"{tpsa_text}; {mw_text}; {hbd_text}."
    )
