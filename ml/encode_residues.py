#!/usr/bin/env python3
"""One-hot encode chromophore-proximal residues from the multiple sequence alignment.

Extracts the residues at selected alignment columns (BR-based indexing, within 5 Å of the
retinal chromophore), adds sequence names and λmax, and encodes each position as 21 tokens
(20 amino acids + gap). Gaps are encoded as an all-zero vector.

Run from the repository root:
    python ml/encode_residues.py                      # 24 positions -> work/encoding/imp24encoded.csv
    python ml/encode_residues.py --add-position 154   # 24 + 1 positions (reverse ablation)
"""
import argparse
from pathlib import Path

import pandas as pd
from Bio import AlignIO
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

AMINO_ACIDS = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'GAP']


def extract_positions(alignment_file, positions, reference_id="5zim-ref"):
    """Return one column per alignment position ('Pos N'), one row per sequence.

    Positions are 1-based alignment columns. The structural reference sequence is skipped.
    """
    alignment = AlignIO.read(alignment_file, "fasta")
    records = [record for record in alignment if record.id != reference_id]
    print(f"Sequences read: {len(records)} (reference '{reference_id}' skipped)")

    rows = [[str(record.seq[pos - 1]) for pos in positions] for record in records]
    return pd.DataFrame(rows, columns=[f"Pos {pos}" for pos in positions])


def one_hot_encode(features):
    """Encode each position as 21 binary columns; gap positions become all zeros."""
    # Replace gaps with a placeholder
    features = features.replace(to_replace='-', value='GAP')

    categories = [AMINO_ACIDS] * features.shape[1]
    encoder = OneHotEncoder(categories=categories, sparse_output=False, handle_unknown='ignore')
    encoded = pd.DataFrame(encoder.fit_transform(features),
                           columns=encoder.get_feature_names_out(features.columns))

    # Handle gaps: set all columns of a gapped position to 0
    for col in features.columns:
        gap_rows = features[col] == 'GAP'
        if gap_rows.any():
            encoded.loc[gap_rows, [f"{col}_{aa}" for aa in AMINO_ACIDS]] = 0
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alignment", default=ROOT / "data/alignment/finaldataset_duplicatefree_with5zim.fas")
    parser.add_argument("--positions", default=ROOT / "data/alignment/imp24.txt",
                        help="text file with one alignment column per line")
    parser.add_argument("--labels", default=ROOT / "data/alignment/labels.csv",
                        help="CSV with Name and lmax, in the same order as the alignment")
    parser.add_argument("--add-position", type=int,
                        help="add one extra alignment column (reverse ablation, e.g. 154)")
    parser.add_argument("--outdir", default=ROOT / "work/encoding")
    args = parser.parse_args()

    with open(args.positions) as file:
        positions = [int(line.strip()) for line in file if line.strip()]
    if args.add_position is not None:
        positions = sorted(positions + [args.add_position])
    print(f"Positions to extract ({len(positions)}): {positions}")

    features = extract_positions(args.alignment, positions)
    labels = pd.read_csv(args.labels)
    if len(labels) != len(features):
        raise SystemExit(f"labels has {len(labels)} rows but the alignment has {len(features)} sequences")

    encoded = one_hot_encode(features)
    final_df = pd.concat([labels[["Name", "lmax"]].reset_index(drop=True), encoded], axis=1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = "imp24encoded.csv" if args.add_position is None else f"imp24encoded_wPos{args.add_position}.csv"
    final_df.to_csv(outdir / name, index=False)
    print(f"Wrote {outdir / name}  shape={final_df.shape}")


if __name__ == "__main__":
    main()
