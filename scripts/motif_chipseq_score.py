import os
import argparse
import pandas as pd
import numpy as np
import pyBigWig
import logging
import sys
import math

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')


def parse_args():
    parser = argparse.ArgumentParser(
        description='''Script preprocesses motif bed files by identifying active (bound) and inactive (unbound) motifs based on overlap with ChIP-Seq peaks. 
Calculates average ChIP-seq signal values from a bigwig file and optionally computes enrichment p-values.''',
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('motif_in', type=str, help='motif sites in csv format. Must contain columns: chrom, start, end.')
    parser.add_argument('bigwig_in', type=str, help='ChIP-Seq signal in bigwig format.')
    parser.add_argument('motif_out', type=str, help='Output CSV/TSV file path for motifs with signal and optional statistics.')
    parser.add_argument('--compute-pvalue', action='store_true',
                        help='Compute p-value for enrichment using random regions near each motif')
    parser.add_argument('--local-boundary', type=int, default=2000,
                        help='Local region boundary in bp around each motif for background sampling (default: 2000)')
    parser.add_argument('--num-samples', type=int, default=1000,
                        help='Number of random regions to sample per motif (default: 1000)')

    return parser.parse_args()


def calculate_signal(bw, chrom, start, end, type='mean'):
    try:
        val = bw.stats(chrom, start, end, type=type)[0]
        return float(val) if val is not None else 0.0
    except RuntimeError:
        return 0.0


def compute_pvalue(bw, chrom, start, end, motif_signal, boundary, num_samples):
    length = end - start
    region_start = max(0, start - boundary)
    region_end = end + boundary
    max_start = region_end - length
    if max_start <= region_start or num_samples < 1:
        return np.nan

    random_starts = np.random.randint(region_start, max_start + 1, size=num_samples)
    bg_signals = [calculate_signal(bw, chrom, rs, rs + length, type='mean') for rs in random_starts]
    bg = np.array(bg_signals, dtype=float)
    mu = np.nanmean(bg)
    sigma = np.nanstd(bg, ddof=1)
    if sigma == 0 or np.isnan(sigma):
        return np.nan

    z = (motif_signal - mu) / sigma
    cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return 1 - cdf


def main():
    args = parse_args()
    motif_in = args.motif_in
    bigwig_in = args.bigwig_in
    motif_out = args.motif_out

    if not os.path.exists(motif_in):
        logging.error(f"Motif file {motif_in} does not exist. Exiting.")
        sys.exit(1)
    df = pd.read_csv(motif_in)

    for col in ['chrom', 'start', 'end']:
        if col not in df.columns:
            logging.error(f"Input file must contain column: {col}. Exiting.")
            sys.exit(1)

    df['start'] = df['start'].astype(int)
    df['end'] = df['end'].astype(int)
    if df.empty:
        logging.info("No motifs to process. Exiting.")
        sys.exit(0)

    if not os.path.exists(bigwig_in):
        logging.error(f"BigWig file {bigwig_in} does not exist. Exiting.")
        sys.exit(1)
    bw = pyBigWig.open(bigwig_in)

    logging.info("Calculating mean signal values from BigWig.")
    df['mean_signalVal'] = df.apply(lambda r: calculate_signal(bw, r.chrom, r.start, r.end, type='mean'), axis=1)

    if args.compute_pvalue:
        logging.info("Computing p-values for signal enrichment using random background sampling.")
        pvals = []
        for idx, row in df.iterrows():
            p = compute_pvalue(
                bw,
                row['chrom'], row['start'], row['end'],
                row['mean_signalVal'],
                args.local_boundary, args.num_samples
            )
            pvals.append(p)
        df['signal_pvalue'] = pvals
    else:
        df['signal_pvalue'] = np.nan

    bw.close()

    compression = 'gzip' if motif_out.endswith('.gz') else None
    df.to_csv(motif_out, index=False, compression=compression)
    logging.info(f"Output written to {motif_out}")


if __name__ == '__main__':
    main()
