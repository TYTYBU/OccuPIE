#!/usr/bin/env python3
"""
Test script for duplex_read_2_covs with editable_pos_only=True.
Uses motif file (allele/variant rows), fasta, and duplexDir to test:
  - reads from a + strand motif and a - strand motif
  - editable_bases ['C'] and ['G']

Run from ACCESS_v2/scripts/test_scripts with: python test_duplex_read_2_covs.py
"""

import os
import sys
import glob
import pandas as pd
import pysam

# Paths (user-configurable)
MOTIF_FILE = "HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC.motifs.csv.gz"
FASTA_FILE = "/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome/hg38_core.fa"
DUPLEX_DIR = "/net/bgm/sherwood/NGS_analysis_proj/data/UltimaGen_ACCESS_DuplexSeq_073025/duplex_out_all_TFs/"


def duplex_read_2_covs(duplex_read, TF_center, flank_len, motif_strand,
                       fasta=None, chrom=None, editable_pos_only=False, editable_bases=None):
    """Copy of function under test (to avoid importing main script which runs argparse)."""
    if editable_bases is None:
        editable_bases = ["C", "G"]
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len
    covs = [0] * (flank_len * 2 + 1)
    start, end = duplex_read["start"], duplex_read["end"]

    if motif_strand == "+":
        i_start = start - flank_start
        i_end = end - flank_start
    else:
        i_start = flank_end - end
        i_end = flank_end - start

    if editable_pos_only:
        if fasta is None or chrom is None:
            raise ValueError("editable_pos_only requires fasta and chrom")
        ref_seq = fasta.fetch(chrom, flank_start, flank_end + 1).upper()
        for i in range(i_start, i_end):
            if 0 <= i <= flank_len * 2:
                if motif_strand == "+":
                    ref_base = ref_seq[i]
                else:
                    ref_base = ref_seq[2 * flank_len - i]
                if ref_base in editable_bases:
                    covs[i] = 1
    else:
        for i in range(i_start, i_end):
            if 0 <= i <= flank_len * 2:
                covs[i] = 1
    return covs


def load_duplex_csv_for_loci(duplex_dir, genomic_loci):
    """Load duplex CSV for genomic_loci (chrom:pos)."""
    chrom, pos = genomic_loci.split(":")
    pos = int(pos)
    for suffix in [".csv.gz", ".csv"]:
        pattern = os.path.join(duplex_dir, f"*{chrom}_{pos}_{pos}{suffix}")
        files = glob.glob(pattern)
        if files:
            path = files[0]
            if path.endswith(".gz"):
                df = pd.read_csv(path, compression="gzip")
            else:
                df = pd.read_csv(path)
            if "chrom" not in df.columns and "chr" in df.columns:
                df = df.rename(columns={"chr": "chrom"})
            return df
    return None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_motif_rows_with_duplex(motif_path, duplex_dir, n_plus=1, n_minus=1):
    """
    Load motif/allele CSV and find one + strand and one - strand row
    for which a duplex CSV exists in duplex_dir.
    Returns (row_plus, row_minus) or (None, None) if not found.
    """
    if not os.path.isfile(motif_path):
        return None, None
    try:
        if motif_path.endswith(".gz"):
            df = pd.read_csv(motif_path, compression="gzip")
        else:
            df = pd.read_csv(motif_path)
    except Exception as e:
        print(f"Could not load motif file: {e}")
        return None, None

    # Prefer genomic_loci column; else build from chrom, pos
    if "genomic_loci" not in df.columns and "chrom" in df.columns and "pos" in df.columns:
        df["genomic_loci"] = df["chrom"].astype(str) + ":" + df["pos"].astype(str)

    plus = df[df["strand"] == "+"]
    minus = df[df["strand"] == "-"]
    row_plus, row_minus = None, None

    for _, r in plus.iterrows():
        loci = r.get("genomic_loci", f"{r['chrom']}:{r['pos']}")
        chrom, pos = str(loci).split(":")[:2]
        pattern = os.path.join(duplex_dir, f"*{chrom}_{pos}_{pos}.csv.gz")
        if glob.glob(pattern):
            row_plus = r
            break
    for _, r in minus.iterrows():
        loci = r.get("genomic_loci", f"{r['chrom']}:{r['pos']}")
        chrom, pos = str(loci).split(":")[:2]
        pattern = os.path.join(duplex_dir, f"*{chrom}_{pos}_{pos}.csv.gz")
        if glob.glob(pattern):
            row_minus = r
            break

    return row_plus, row_minus


def main():
    # Resolve motif file path (check script dir and parent scripts dir)
    motif_path = MOTIF_FILE
    if not os.path.isabs(motif_path):
        for base in [SCRIPT_DIR, os.path.join(SCRIPT_DIR, ".."), "/net/bgm/sherwood/factorbook_data/UltimaGen/motif_features_v2"]:
            cand = os.path.join(base, motif_path)
            if os.path.isfile(cand):
                motif_path = cand
                break
        if not motif_path.endswith(".gz"):
            cand = motif_path.replace("motifs.csv.gz", "motif_features.csv")
            if os.path.isfile(cand):
                motif_path = cand

    # Fallback: use a known locus with both + and - motifs (chr1:2947398)
    allele_path = "/net/bgm/sherwood/NGS_analysis_proj/data/ACCESS_central/HepG2_phased/HepG2_variants_on_TF_motifs.csv"
    row_plus, row_minus = find_motif_rows_with_duplex(motif_path, DUPLEX_DIR)
    if row_plus is None or row_minus is None:
        print("Using fallback: loading variant rows from HepG2_variants_on_TF_motifs.csv for chr1:2947398")
        if os.path.isfile(allele_path):
            df = pd.read_csv(allele_path)
            if "pos_hg38" in df.columns:
                df = df[(df["chrom"] == "chr1") & (df["pos_hg38"] == 2947398)]
            else:
                df = df[df.get("genomic_loci", df.get("variant_id", "")).astype(str).str.contains("chr1:2947398", na=False)]
            if "pos_hg38" in df.columns:
                df = df.copy()
                df["genomic_loci"] = df["chrom"].astype(str) + ":" + df["pos_hg38"].astype(str)
            if "pos" not in df.columns and "pos_hg38" in df.columns:
                df = df.rename(columns={"pos_hg38": "pos"})
            plus = df[df["strand"] == "+"]
            minus = df[df["strand"] == "-"]
            row_plus = plus.iloc[0] if len(plus) else None
            row_minus = minus.iloc[0] if len(minus) else None

    if row_plus is None or row_minus is None:
        print("Could not find one + and one - strand motif with duplex data. Using synthetic rows for chr1:2947398.")
        chrom, pos = "chr1", 2947398
        row_plus = pd.Series({
            "chrom": chrom, "pos": pos, "start": 2947385, "end": 2947399, "strand": "+",
            "genomic_loci": f"{chrom}:{pos}"
        })
        row_minus = pd.Series({
            "chrom": chrom, "pos": pos, "start": 2947382, "end": 2947399, "strand": "-",
            "genomic_loci": f"{chrom}:{pos}"
        })

    flank_len = 150
    if not os.path.isfile(FASTA_FILE):
        print(f"Fasta not found: {FASTA_FILE}")
        sys.exit(1)
    if not os.path.isdir(DUPLEX_DIR):
        print(f"Duplex dir not found: {DUPLEX_DIR}")
        sys.exit(1)

    fasta = pysam.FastaFile(FASTA_FILE)
    genomic_loci = row_plus.get("genomic_loci", f"{row_plus['chrom']}:{row_plus['pos']}")
    df_duplex = load_duplex_csv_for_loci(DUPLEX_DIR, str(genomic_loci))
    if df_duplex is None or len(df_duplex) == 0:
        print(f"No duplex CSV for {genomic_loci}")
        sys.exit(1)

    # Build duplex_read dicts from first few rows (parse mutations for compatibility)
    def row_to_duplex(r):
        mut_str = r.get("mutations", "")
        parts = str(mut_str).split("|")
        muts = []
        chrom = r.get("chrom", genomic_loci.split(":")[0])
        for m in parts:
            m = m.strip()
            if not m:
                continue
            segs = m.split(":")
            if len(segs) >= 4:
                # Either chrom:pos:ref:alt or pos:ref:alt:qual
                try:
                    pos = int(segs[1])
                    muts.append((segs[0], pos, segs[2].upper(), segs[3].upper()))
                except ValueError:
                    pos = int(segs[0])
                    muts.append((chrom, pos, segs[1].upper(), segs[2].upper()))
            elif len(segs) == 3:
                muts.append((chrom, int(segs[0]), segs[1].upper(), segs[2].upper()))
        return {"start": int(r["start"]), "end": int(r["end"]), "mutations": muts}

    n_test = min(3, len(df_duplex))
    test_reads = [row_to_duplex(df_duplex.iloc[i]) for i in range(n_test)]

    def center(row):
        s, e = row["start"], row["end"]
        return int((s + e) / 2) if row["strand"] == "+" else int((s + e) / 2 + 0.5)

    print("=" * 60)
    print("duplex_read_2_covs test (editable_pos_only=True)")
    print("=" * 60)
    print(f"Fasta: {FASTA_FILE}")
    print(f"Duplex dir: {DUPLEX_DIR}")
    print(f"Flank length: {flank_len}")
    print()

    for strand_label, row in [("+ strand motif", row_plus), ("- strand motif", row_minus)]:
        chrom = row["chrom"]
        TF_center = center(row)
        strand = row["strand"]
        flank_start = TF_center - flank_len
        flank_end = TF_center + flank_len
        ref_seq = fasta.fetch(chrom, flank_start, flank_end + 1).upper()
        print(f"--- {strand_label} (chrom={chrom}, TF_center={TF_center}, strand={strand}) ---")
        print(f"Ref sequence length: {len(ref_seq)} (expected {2 * flank_len + 1})")
        # Show a short slice and C/G positions
        n_show = 40
        mid = len(ref_seq) // 2
        seg = ref_seq[mid - n_show // 2 : mid + n_show // 2]
        c_pos = [i for i, b in enumerate(ref_seq) if b == "C"]
        g_pos = [i for i, b in enumerate(ref_seq) if b == "G"]
        print(f"Ref segment around center (relative pos -{n_show//2}..{n_show//2}): {seg}")
        print(f"Number of C in full flank: {len(c_pos)}, G: {len(g_pos)}")
        print()

        for read_idx, duplex_read in enumerate(test_reads):
            print(f"  Read {read_idx + 1}: start={duplex_read['start']}, end={duplex_read['end']}")

            covs_C = duplex_read_2_covs(
                duplex_read, TF_center, flank_len, strand,
                fasta=fasta, chrom=chrom,
                editable_pos_only=True, editable_bases=["C"]
            )
            covs_G = duplex_read_2_covs(
                duplex_read, TF_center, flank_len, strand,
                fasta=fasta, chrom=chrom,
                editable_pos_only=True, editable_bases=["G"]
            )

            sum_C, sum_G = sum(covs_C), sum(covs_G)
            print(f"    editable_bases=['C']: sum(covs)={sum_C}")
            print(f"    editable_bases=['G']: sum(covs)={sum_G}")

            # Sanity: positions with 1 in covs_C should be C in ref; covs_G only G
            warnings = []
            for i in range(len(covs_C)):
                if covs_C[i] == 1:
                    ref_base = ref_seq[i] if strand == "+" else ref_seq[2 * flank_len - i]
                    if ref_base != "C":
                        warnings.append(f"covs_C[{i}]=1 but ref_base={ref_base!r}")
            for i in range(len(covs_G)):
                if covs_G[i] == 1:
                    ref_base = ref_seq[i] if strand == "+" else ref_seq[2 * flank_len - i]
                    if ref_base != "G":
                        warnings.append(f"covs_G[{i}]=1 but ref_base={ref_base!r}")
            if warnings:
                for w in warnings:
                    print(f"    WARNING: {w}")
            else:
                print("    Sanity check: all covs positions match ref C/G.")
            print()
        print()

    fasta.close()
    print("Done.")


if __name__ == "__main__":
    main()
