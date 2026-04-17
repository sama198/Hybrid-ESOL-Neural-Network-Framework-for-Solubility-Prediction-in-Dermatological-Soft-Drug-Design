"""
derm_features.py – RDKit feature computation for the derm solubility pipeline.

Exports:
    compute_features(smiles) -> dict[str, float] | None

The returned dict contains:
  - 16 RDKit physicochemical descriptors
  - 6 engineered cross-terms
  - 1 ESOL approximation (Delaney 2004) used as the model's physics-based anchor
  - 512 Morgan fingerprint bits (radius=2)

Imported by: derm_train.py, derm_pipeline.py
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Shared fingerprint generator – radius 2, 512 bits.
# Module-level so it is created once and reused across all calls.
_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


def compute_features(smiles: str) -> dict[str, float] | None:
    """
    Compute all model features from a SMILES string.

    Returns None for invalid / unparseable SMILES.
    The dict is consistent across every call: same keys, same order.
    Use pd.DataFrame([compute_features(smi)]) to get a single-row DataFrame.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n_heavy  = mol.GetNumHeavyAtoms()
    n_hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (6, 1))

    lp   = Descriptors.MolLogP(mol)
    mw   = Descriptors.MolWt(mol)
    rb   = rdMolDescriptors.CalcNumRotatableBonds(mol)
    csp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd  = rdMolDescriptors.CalcNumHBD(mol)
    hba  = rdMolDescriptors.CalcNumHBA(mol)

    # ── physicochemical descriptors ──────────────────────────────────────────
    feats: dict[str, float] = {
        "MolWt":           mw,
        "LogP":            lp,
        "TPSA":            tpsa,
        "HDonors":         hbd,
        "HAcceptors":      hba,
        "RotatableBonds":  rb,
        "FractionCSP3":    csp3,
        "RingCount":       rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount":  n_heavy,
        "MolMR":           Descriptors.MolMR(mol),
        "FormalCharge":    sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "BertzCT":         Descriptors.BertzCT(mol),
        "BalabanJ":        Descriptors.BalabanJ(mol),
        "LabuteASA":       Descriptors.LabuteASA(mol),
        "AromaticRings":   rdMolDescriptors.CalcNumAromaticRings(mol),
        "AliphaticRings":  rdMolDescriptors.CalcNumAliphaticRings(mol),
        "HeteroatomRatio": n_hetero / n_heavy if n_heavy > 0 else 0.0,
        # ── engineered cross-terms ───────────────────────────────────────────
        "LogP_sq":         lp ** 2,
        "TPSA_sq":         tpsa ** 2,
        "LogP_x_TPSA":     lp * tpsa,
        "LogP_x_HDonors":  lp * hbd,
        "TPSA_per_MolWt":  tpsa / (mw + 1e-6),
        "LogP_x_MolWt":    lp * mw,
        # ── Delaney ESOL approximation (Delaney 2004) ────────────────────────
        # Strong physics-based prior; anchors the model's residual learning.
        # Explicitly captures the -6 to -3 logS region typical of derm drugs.
        "ESOL_approx": (
            0.16
            - 0.63 * lp
            - 0.0062 * mw
            + 0.066 * rb
            - 0.74 * (1.0 - csp3)
        ),
    }

    # ── Morgan fingerprint bits (512 bits, radius 2) ─────────────────────────
    for i, bit in enumerate(_MFPGEN.GetFingerprint(mol)):
        feats[f"MFP_{i}"] = float(bit)

    return feats
