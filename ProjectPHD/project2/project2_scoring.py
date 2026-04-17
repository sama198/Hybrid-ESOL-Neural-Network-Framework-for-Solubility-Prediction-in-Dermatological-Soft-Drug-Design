import math
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


def clipped_linear_score(x, low_bad, low_good, high_good, high_bad):
    """
    Piecewise desirability function from 0 to 1.

    - 0 below low_bad
    - rises to 1 between low_bad and low_good
    - stays 1 between low_good and high_good
    - falls to 0 between high_good and high_bad
    - 0 above high_bad
    """
    if x <= low_bad:
        return 0.0
    if low_bad < x < low_good:
        return (x - low_bad) / (low_good - low_bad)
    if low_good <= x <= high_good:
        return 1.0
    if high_good < x < high_bad:
        return (high_bad - x) / (high_bad - high_good)
    return 0.0


def decreasing_score(x, good, bad):
    """
    Best when x is small.
    1 at <= good, 0 at >= bad.
    """
    if x <= good:
        return 1.0
    if x >= bad:
        return 0.0
    return (bad - x) / (bad - good)


def increasing_score(x, bad, good):
    """
    Best when x is large.
    0 at <= bad, 1 at >= good.
    """
    if x <= bad:
        return 0.0
    if x >= good:
        return 1.0
    return (x - bad) / (good - bad)


def compute_basic_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "RotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }


def soft_drug_score(smiles, predicted_logS):
    props = compute_basic_properties(smiles)
    if props is None:
        return None

    # 1) Solubility desirability
    # Best in a derm-friendly range:
    # too soluble -> less local retention
    # too insoluble -> formulation problem
    sol_score = clipped_linear_score(
        predicted_logS,
        low_bad=-7.5,
        low_good=-5.5,
        high_good=-2.5,
        high_bad=-1.0,
    )

    # 2) LogP desirability
    # Prefer moderate-high lipophilicity for topical retention/permeation balance
    logp_score = clipped_linear_score(
        props["LogP"],
        low_bad=1.0,
        low_good=2.5,
        high_good=5.5,
        high_bad=7.0,
    )

    # 3) TPSA desirability
    # Moderate/lower usually better than very high for skin delivery
    tpsa_score = clipped_linear_score(
        props["TPSA"],
        low_bad=5.0,
        low_good=20.0,
        high_good=90.0,
        high_bad=120.0,
    )

    # 4) Molecular weight desirability
    mw_score = decreasing_score(
        props["MolWt"],
        good=350.0,
        bad=650.0,
    )

    # 5) H-bond donor desirability
    hbd_score = decreasing_score(
        props["HBD"],
        good=1.0,
        bad=4.0,
    )

    final_score = (
        0.35 * sol_score +
        0.25 * logp_score +
        0.15 * tpsa_score +
        0.15 * mw_score +
        0.10 * hbd_score
    )

    return {
        "predicted_logS": predicted_logS,
        "MolWt": props["MolWt"],
        "LogP": props["LogP"],
        "TPSA": props["TPSA"],
        "HBD": props["HBD"],
        "HBA": props["HBA"],
        "RotBonds": props["RotBonds"],
        "sol_score": sol_score,
        "logp_score": logp_score,
        "tpsa_score": tpsa_score,
        "mw_score": mw_score,
        "hbd_score": hbd_score,
        "final_score": final_score,
    }


def short_interpretation(result):
    if result is None:
        return "Invalid molecule"

    score = result["final_score"]
    logS = result["predicted_logS"]
    logP = result["LogP"]

    if score >= 0.90:
        label = "Excellent derm candidate"
    elif score >= 0.75:
        label = "Good derm candidate"
    elif score >= 0.60:
        label = "Moderate candidate"
    else:
        label = "Poor derm candidate"

    if -5.5 <= logS <= -2.5:
        sol = "optimal solubility"
    elif logS < -5.5:
        sol = "very low solubility"
    else:
        sol = "high solubility"

    if logP > 5:
        lip = "high lipophilicity"
    elif logP < 2:
        lip = "low lipophilicity"
    else:
        lip = "balanced lipophilicity"

    return f"{label} ({sol}, {lip})"


def interpret_soft_drug_result(result):
    if result is None:
        return "Invalid molecule."

    score = result["final_score"]
    logS = result["predicted_logS"]
    logP = result["LogP"]
    tpsa = result["TPSA"]
    mw = result["MolWt"]
    hbd = result["HBD"]

    if score >= 0.90:
        level = "Excellent dermatological candidate"
    elif score >= 0.75:
        level = "Good dermatological candidate"
    elif score >= 0.60:
        level = "Moderate candidate"
    else:
        level = "Low-priority candidate"

    if -5.5 <= logS <= -2.5:
        sol_text = "favorable solubility window for dermal retention and formulation balance"
    elif logS < -5.5:
        sol_text = "very low solubility, which may support local retention but could complicate formulation"
    else:
        sol_text = "relatively high solubility for the intended dermal profile"

    if 2.5 <= logP <= 5.5:
        logp_text = "well-positioned lipophilicity for skin partitioning"
    elif logP < 2.5:
        logp_text = "somewhat low lipophilicity for a topical retention strategy"
    else:
        logp_text = "high lipophilicity, which may favor retention but should be formulation-checked"

    if 20 <= tpsa <= 90:
        tpsa_text = "acceptable polarity for dermal permeation"
    elif tpsa < 20:
        tpsa_text = "low polarity, potentially favorable for crossing lipid barriers"
    else:
        tpsa_text = "high polarity, which may limit dermal permeation"

    if mw <= 350:
        mw_text = "molecular weight is favorable"
    elif mw <= 500:
        mw_text = "molecular weight is still reasonable"
    else:
        mw_text = "molecular weight may be a limitation"

    if hbd <= 1:
        hbd_text = "hydrogen-bond donation is favorable"
    elif hbd <= 2:
        hbd_text = "hydrogen-bond donation is acceptable"
    else:
        hbd_text = "hydrogen-bond donation may penalize permeation"

    return (
        f"{level}: {sol_text}; {logp_text}; "
        f"{tpsa_text}; {mw_text}; {hbd_text}."
    )
