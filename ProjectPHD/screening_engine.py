"""
In silico screening engine for dermatological soft drug candidates.

Integrates three prediction modules:
  1. Solubility (logS)        — ML regression on molecular descriptors
  2. Skin permeation (logKp)  — Potts-Guy equation + ML-ready architecture
  3. Deactivation potential   — SMARTS-based labile-bond scoring

All three feed a shared PyTorch multi-task model (SoftDrugScreenerMLP)
that can be trained jointly once enough labelled data exists for each task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# ──────────────────────────────────────────────────────────────────────────────
# 1.  FEATURE EXTRACTION  (same pipeline used in project2train_model.py)
# ──────────────────────────────────────────────────────────────────────────────

_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


def compute_features(smiles: str) -> dict[str, float] | None:
    """
    Compute all molecular descriptors + Morgan fingerprints for one SMILES.
    Returns None if the SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n_heavy  = mol.GetNumHeavyAtoms()
    n_hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (6, 1))

    # ── base physicochemical descriptors ──────────────────────────────────────
    feats: dict[str, float] = {
        "MolWt":             Descriptors.MolWt(mol),
        "LogP":              Descriptors.MolLogP(mol),
        "TPSA":              Descriptors.TPSA(mol),
        "HDonors":           rdMolDescriptors.CalcNumHBD(mol),
        "HAcceptors":        rdMolDescriptors.CalcNumHBA(mol),
        "RotatableBonds":    rdMolDescriptors.CalcNumRotatableBonds(mol),
        "FractionCSP3":      rdMolDescriptors.CalcFractionCSP3(mol),
        "RingCount":         rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount":    n_heavy,
        "MolMR":             Descriptors.MolMR(mol),
        "FormalCharge":      sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        # extra RDKit descriptors
        "BertzCT":           Descriptors.BertzCT(mol),
        "BalabanJ":          Descriptors.BalabanJ(mol),
        "LabuteASA":         Descriptors.LabuteASA(mol),
        "AromaticRings":     rdMolDescriptors.CalcNumAromaticRings(mol),
        "AliphaticRings":    rdMolDescriptors.CalcNumAliphaticRings(mol),
        "HeteroatomRatio":   n_hetero / n_heavy if n_heavy > 0 else 0.0,
    }

    # ── engineered features ───────────────────────────────────────────────────
    lp, mw, rb, csp3, tpsa = (
        feats["LogP"], feats["MolWt"], feats["RotatableBonds"],
        feats["FractionCSP3"], feats["TPSA"],
    )
    feats.update({
        "LogP_sq":        lp ** 2,
        "TPSA_sq":        tpsa ** 2,
        "LogP_x_TPSA":    lp * tpsa,
        "LogP_x_HDonors": lp * feats["HDonors"],
        "TPSA_per_MolWt": tpsa / (mw + 1e-6),
        "LogP_x_MolWt":   lp * mw,
        # ESOL-inspired approximation (Delaney 2004)
        "ESOL_approx": 0.16 - 0.63 * lp - 0.0062 * mw + 0.066 * rb - 0.74 * (1 - csp3),
    })

    # ── Morgan fingerprints (512 bits) ────────────────────────────────────────
    fp_bits = list(_MFPGEN.GetFingerprint(mol))
    for i, bit in enumerate(fp_bits):
        feats[f"MFP_{i}"] = float(bit)

    return feats


# ──────────────────────────────────────────────────────────────────────────────
# 2.  SKIN PERMEATION MODULE  (logKp)
# ──────────────────────────────────────────────────────────────────────────────

def potts_guy_logKp(logP: float, mw: float) -> float:
    """
    Potts & Guy (1992) equation for skin permeability coefficient.
    logKp (cm/s) = 0.71 * logP - 0.0061 * MW - 6.3

    Interpretation:
      logKp > -3  →  high permeation   (good for topical delivery)
      -4 to -3    →  moderate
      < -4        →  low (poor skin penetration)
    """
    return 0.71 * logP - 0.0061 * mw - 6.3


def permeation_class(logKp: float) -> str:
    if logKp > -3:
        return "HIGH"
    elif logKp > -4:
        return "MODERATE"
    else:
        return "LOW"


# ──────────────────────────────────────────────────────────────────────────────
# 3.  DEACTIVATION POTENTIAL MODULE
# ──────────────────────────────────────────────────────────────────────────────

# SMARTS patterns for bonds cleaved by skin/plasma esterases or hydrolases.
# Each entry: (name, SMARTS, weight)
# Higher weight = stronger evidence of a soft-drug labile handle.
_LABILE_PATTERNS: list[tuple[str, str, float]] = [
    # ── high-confidence ──────────────────────────────────────────────────────
    ("ester",               "[CX3](=O)[OX2][#6]",               1.0),
    ("carbonate_ester",     "[OX2][CX3](=O)[OX2]",              1.2),
    ("carbamate",           "[NX3][CX3](=O)[OX2]",              0.9),
    ("thioester",           "[CX3](=O)[SX2][#6]",               0.8),
    # ── moderate confidence ───────────────────────────────────────────────────
    ("acyl_halide",         "[CX3](=O)[F,Cl,Br]",               0.7),
    ("anhydride",           "[CX3](=O)[OX2][CX3](=O)",          0.7),
    # ── soft-corticosteroid patterns ─────────────────────────────────────────
    ("c17_ester_steroid",   "[C@@H]1CC[C@H]2[C@@H]1CC[C@H]3OC(=O)",  1.5),
    ("halomethyl_ketone",   "[CX3](=O)[CH2][F,Cl,Br]",          1.3),
]

_COMPILED = [
    (name, Chem.MolFromSmarts(smarts), w)
    for name, smarts, w in _LABILE_PATTERNS
    if Chem.MolFromSmarts(smarts) is not None
]


@dataclass
class DeactivationResult:
    score: float                          # 0 (none) → 1 (strong soft-drug potential)
    hits: list[tuple[str, int]] = field(default_factory=list)   # (name, match_count)
    label: str = ""

    def __post_init__(self):
        if self.score >= 0.6:
            self.label = "HIGH soft-drug potential"
        elif self.score >= 0.3:
            self.label = "MODERATE soft-drug potential"
        else:
            self.label = "LOW soft-drug potential (consider adding labile handle)"


def score_deactivation(smiles: str) -> DeactivationResult:
    """
    Score the controlled-deactivation potential of a molecule.
    Looks for hydrolysable bonds that esterases/plasma enzymes would cleave,
    converting an active drug into an inactive metabolite.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return DeactivationResult(score=0.0, hits=[], label="INVALID SMILES")

    total_weight = 0.0
    hits = []

    for name, pattern, weight in _COMPILED:
        matches = mol.GetSubstructMatches(pattern)
        if matches:
            count = len(matches)
            total_weight += weight * min(count, 2)   # cap at 2 matches per pattern
            hits.append((name, count))

    # Normalise to [0, 1]: score of 1 requires at least 3 weighted matches
    score = min(total_weight / 3.0, 1.0)
    return DeactivationResult(score=round(score, 3), hits=hits)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  PYTORCH MULTI-TASK MODEL
# ──────────────────────────────────────────────────────────────────────────────

class SoftDrugScreenerMLP(nn.Module):
    """
    Multi-task MLP for dermatological soft drug screening.

    Shared encoder learns a molecular representation useful for all three tasks.
    Three task-specific heads then predict each property independently.

    Tasks
    -----
    1. logS          — regression,  trained on solubility_processed.csv
    2. logKp         — regression,  Potts-Guy labels bootstrapped from LogP/MW
    3. deactivation  — regression,  SMARTS-derived score (0–1)

    Training
    --------
    Use MultiTaskLoss (weighted sum of MSE losses) so you can control how much
    each task contributes to the shared representation.
    """

    def __init__(self, input_dim: int, dropout: float = 0.3):
        super().__init__()

        # ── shared encoder ────────────────────────────────────────────────────
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),

            nn.Linear(128, 64),
            nn.ReLU(),
        )

        # ── task heads ────────────────────────────────────────────────────────
        self.head_logS = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        self.head_logKp = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        # sigmoid → output in (0, 1) matches the deactivation score range
        self.head_deact = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared = self.encoder(x)
        return (
            self.head_logS(shared),    # predicted logS
            self.head_logKp(shared),   # predicted logKp
            self.head_deact(shared),   # deactivation score 0→1
        )


class MultiTaskLoss(nn.Module):
    """
    Weighted sum of MSE losses for the three tasks.
    Weights can be tuned to balance the contribution of each task
    to the shared encoder's gradients.
    """

    def __init__(
        self,
        w_logS: float = 1.0,
        w_logKp: float = 0.5,
        w_deact: float = 0.5,
    ):
        super().__init__()
        self.w = torch.tensor([w_logS, w_logKp, w_deact])
        self.mse = nn.MSELoss()

    def forward(
        self,
        preds: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        losses = torch.stack([
            self.mse(p, t) for p, t in zip(preds, targets)
        ])
        return (self.w.to(losses.device) * losses).sum()


# ──────────────────────────────────────────────────────────────────────────────
# 5.  COMPOSITE SCREENING ENGINE
# ──────────────────────────────────────────────────────────────────────────────

# Developability thresholds for dermatological soft drugs
# Note: logKp from Potts-Guy is for passive diffusion in pure water.
# Real topical formulations (with ethanol, PG, IPM) improve penetration by
# ~1-2 log units, so a threshold of -6.0 already covers most topical drugs.
_THRESHOLDS = {
    # Skin permeation: Potts-Guy logKp (cm/s)
    # Hydrocortisone ~ -6.5, Testosterone ~ -3.0, Estradiol ~ -3.5
    "logKp_min":    -6.5,   # below this: needs strong penetration enhancer
    # Aqueous solubility logS (mol/L) — topical vehicles help, lenient threshold
    "logS_min":     -5.0,
    # LogP: lipophilicity sweet spot for skin penetration
    # Too low (<1): stays in aqueous phase; too high (>5): trapped in stratum corneum
    "logP_min":      1.0,
    "logP_max":      5.0,
    # MW: transdermal sweet spot (Potts-Guy validated up to ~600 Da)
    "mw_max":       500.0,
    # Deactivation score: must have at least one labile handle
    "deact_min":     0.3,
}


@dataclass
class DevelopabilityReport:
    compound:     str
    smiles:       str
    logS:         float | None   # from ML model or None if not available
    logKp:        float
    permeation:   str
    deactivation: DeactivationResult
    logP:         float
    mw:           float
    flags:        list[str]      # list of warnings/failures
    score:        float          # 0–100 composite developability score

    def __str__(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"  Compound : {self.compound}",
            f"  SMILES   : {self.smiles[:60]}{'...' if len(self.smiles)>60 else ''}",
            f"{'='*60}",
            f"  logS (predicted)   : {self.logS:.3f}" if self.logS is not None else "  logS               : N/A (model not loaded)",
            f"  logKp (Potts-Guy)  : {self.logKp:.3f}  [{self.permeation}]",
            f"  Deactivation score : {self.deactivation.score:.3f}  [{self.deactivation.label}]",
            f"    Labile handles   : {', '.join(f'{n}(×{c})' for n,c in self.deactivation.hits) or 'none'}",
            f"  LogP               : {self.logP:.3f}",
            f"  MW                 : {self.mw:.1f} Da",
            f"{'─'*60}",
            f"  Developability     : {self.score:.0f} / 100",
        ]
        if self.flags:
            lines.append("  Warnings:")
            for f in self.flags:
                lines.append(f"    [!] {f}")
        else:
            lines.append("  [OK] Passes all thresholds")
        lines.append("=" * 60)
        return "\n".join(lines)


def screen(
    smiles: str,
    compound_name: str = "Unknown",
    logS_model=None,          # optional: fitted sklearn pipeline or PyTorch model
    logS_scaler=None,         # optional: fitted StandardScaler for the PyTorch path
    logS_selector=None,       # optional: fitted SelectKBest
) -> DevelopabilityReport:
    """
    Run the full in silico screening pipeline for one compound.

    Parameters
    ----------
    smiles          : SMILES string of the candidate molecule
    compound_name   : human-readable name (for the report)
    logS_model      : fitted model that accepts a feature vector and returns logS.
                      Can be None (logS will be reported as N/A).
    logS_scaler     : StandardScaler fitted on training data
    logS_selector   : SelectKBest fitted on training data
    """
    feats = compute_features(smiles)
    if feats is None:
        return DevelopabilityReport(
            compound=compound_name, smiles=smiles,
            logS=None, logKp=0.0, permeation="INVALID",
            deactivation=DeactivationResult(0.0, [], "INVALID SMILES"),
            logP=0.0, mw=0.0, flags=["Invalid SMILES"], score=0.0,
        )

    logP = feats["LogP"]
    mw   = feats["MolWt"]

    # ── Module 2: skin permeation ─────────────────────────────────────────────
    logKp = potts_guy_logKp(logP, mw)

    # ── Module 3: deactivation ────────────────────────────────────────────────
    deact = score_deactivation(smiles)

    # ── Module 1: solubility (optional — requires a trained model) ────────────
    logS: float | None = None
    if logS_model is not None:
        feat_df = pd.DataFrame([feats])
        # align columns expected by the pipeline
        if logS_selector is not None:
            try:
                feat_arr = logS_selector.transform(feat_df[feat_df.columns.intersection(
                    pd.Index([f"MFP_{i}" for i in range(512)] +
                             list(feats.keys())[:25]))])
                if logS_scaler is not None:
                    feat_arr = logS_scaler.transform(feat_arr)
                logS = float(logS_model.predict(feat_arr)[0])
            except Exception:
                logS = None
        else:
            try:
                logS = float(logS_model.predict(feat_df)[0])
            except Exception:
                logS = None

    # ── Composite scoring and flags ───────────────────────────────────────────
    flags: list[str] = []
    passed = 0
    total  = 5

    if logKp < _THRESHOLDS["logKp_min"]:
        flags.append(f"Poor skin permeation (logKp={logKp:.2f} < {_THRESHOLDS['logKp_min']})")
    else:
        passed += 1

    if logS is not None and logS < _THRESHOLDS["logS_min"]:
        flags.append(f"Very low solubility (logS={logS:.2f} < {_THRESHOLDS['logS_min']})")
    else:
        passed += 1   # give benefit of doubt if logS not available

    if not (_THRESHOLDS["logP_min"] <= logP <= _THRESHOLDS["logP_max"]):
        flags.append(f"LogP={logP:.2f} outside sweet spot ({_THRESHOLDS['logP_min']}–{_THRESHOLDS['logP_max']})")
    else:
        passed += 1

    if mw > _THRESHOLDS["mw_max"]:
        flags.append(f"MW={mw:.1f} Da exceeds limit ({_THRESHOLDS['mw_max']} Da)")
    else:
        passed += 1

    if deact.score < _THRESHOLDS["deact_min"]:
        flags.append(f"Low deactivation potential (score={deact.score:.2f}) — consider adding ester handle")
    else:
        passed += 1

    composite_score = round((passed / total) * 100)

    return DevelopabilityReport(
        compound=compound_name, smiles=smiles,
        logS=logS, logKp=logKp,
        permeation=permeation_class(logKp),
        deactivation=deact,
        logP=logP, mw=mw,
        flags=flags,
        score=composite_score,
    )


# ──────────────────────────────────────────────────────────────────────────────
# 6.  DEMO  — run directly to screen the derm.csv API compounds
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os, sys
    # ensure UTF-8 output on Windows terminals
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
    derm_path = os.path.join(DATA_DIR, "derm.csv")

    df = pd.read_csv(derm_path)
    df.columns = df.columns.str.strip()

    # Screen unique APIs only
    apis = df.drop_duplicates("api_name")[["api_name", "api_smiles"]]

    print("\nDermatological Soft Drug Candidate Screening")
    print("=" * 60)

    reports: list[DevelopabilityReport] = []
    for _, row in apis.iterrows():
        report = screen(row["api_smiles"], compound_name=row["api_name"])
        reports.append(report)
        print(report)

    # ── Soft drug design demo ─────────────────────────────────────────────────
    # Show how esterification of a parent drug improves soft-drug profile.
    # Example: Hydrocortisone vs. Hydrocortisone-17-butyrate (soft corticosteroid)
    print("\n" + "=" * 60)
    print("Soft Drug Design Demo: Parent vs. Ester Prodrug")
    print("=" * 60)
    soft_drug_pairs = [
        ("Hydrocortisone (parent)",
         "CC12CCC3C(CCC4=CC(=O)C=C[C@@]43C)C1CCC2(O)C(=O)CO"),
        ("Hydrocortisone-17-butyrate (soft drug)",
         "CCCC(=O)O[C@@]1(C(=O)CO)CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)[C@H]3CC[C@]12C"),
        ("Diclofenac (parent)",
         "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
        ("Diclofenac diethylamine ester (soft drug concept)",
         "CCOC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ]
    for name, smi in soft_drug_pairs:
        r = screen(smi, compound_name=name)
        print(r)

    # Summary table
    summary = pd.DataFrame([{
        "Compound":      r.compound,
        "logKp":         round(r.logKp, 2),
        "Permeation":    r.permeation,
        "Deact. score":  r.deactivation.score,
        "Deact. label":  r.deactivation.label.split("(")[0].strip(),
        "LogP":          round(r.logP, 2),
        "MW (Da)":       round(r.mw, 1),
        "Dev. score":    r.score,
        "Flags":         len(r.flags),
    } for r in reports])

    print("\nSummary Table")
    print(summary.sort_values("Dev. score", ascending=False).to_string(index=False))
