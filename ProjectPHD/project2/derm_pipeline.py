"""
derm_pipeline.py – CLI entry point for batch screening.

Run with:
    python derm_pipeline.py --input candidates.csv --output results.csv

Input CSV must contain at minimum:
    compound_name   name or ID of the compound
    smiles          SMILES string

All prediction logic lives in derm_inference.py.
This file is only responsible for reading the input CSV, calling screen_df(),
and writing the output CSV.

Output columns
--------------
compound_name, smiles, predicted_logS, esol_approx, correction,
soft_drug_score, sol_score, logp_score, tpsa_score, mw_score, hbd_score,
LogP, TPSA, MolWt, HBD, interpretation, detail
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from derm_inference import screen_df

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_INPUT  = os.path.join(_HERE, "candidates.csv")
DEFAULT_OUTPUT = os.path.join(_HERE, "screening_results.csv")


def run(input_path: str, output_path: str) -> pd.DataFrame:
    """Read candidates CSV, score every molecule, save + return ranked results."""

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}\n"
            "Provide a CSV with columns 'compound_name' and 'smiles'."
        )

    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} candidates from {input_path}")

    results = screen_df(df, smiles_col="smiles", name_col="compound_name")

    if results.empty:
        print("No valid molecules found in input file.")
        return results

    results.to_csv(output_path, index=False)

    n_total   = len(df)
    n_scored  = len(results)
    n_skipped = n_total - n_scored
    print(f"\nProcessed: {n_scored} valid  |  {n_skipped} skipped")
    print(f"Results saved to: {output_path}\n")

    display_cols = [
        "compound_name", "predicted_logS", "LogP", "MolWt",
        "soft_drug_score", "interpretation",
    ]
    available = [c for c in display_cols if c in results.columns]
    print("── Top 10 candidates ──────────────────────────────────────────────")
    pd.set_option("display.max_colwidth", None)
    print(results.head(10)[available].to_string(index=True))
    print()

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Derm soft-drug screening pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",  default=DEFAULT_INPUT,
                        help="Path to input CSV (columns: compound_name, smiles)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Path for output CSV")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.input, args.output)
