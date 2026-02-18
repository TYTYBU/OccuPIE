import os
import argparse
import pyranges as pr
import pandas as pd
import numpy as np
import pyBigWig
import logging
import gzip
import sys

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Script preprocesses motif bed files by identifying active (bound) and inactive (unbound) motifs based on overlap with ChIP-Seq peaks. It calculates average ChIP-seq signal values from a bigwig file and outputs a comprehensive bed file.',
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('fimo_in', type=str, help='FIMO predicted motif sites in tsv format.')
    parser.add_argument('narrowPeak_in', type=str, help='ChIP-Seq narrow peaks in bed format.')
    parser.add_argument('bigwig_in', type=str, help='ChIP-Seq signal in bigwig format.')
    parser.add_argument('motif_out', type=str, help='Bed file output path.')
    parser.add_argument('--TF_name', type=str, default='TF', help='Optional name of the transcription factor.')

    parser.add_argument('--fimo_pVal_thres',
                        type=float,
                        default=0.0001,
                        help=('Min fimo score for both active and inactive motifs. \n'
                              'Default: 0.0001'))

    parser.add_argument('--chipseq_qVal_thres',
                        type=float,
                        default=0.05,
                        help=('Min chipseq qVal for active motifs. For inactive motifs: -1. \n'
                              'Default: 0.05'))

    return parser.parse_args()


def calculate_mean_signal(bw, chrom, start, end):
    try:
        mean_signal = bw.stats(chrom, start, end, type="mean")[0]
        return mean_signal if mean_signal is not None else 0.0
    except RuntimeError:
        return 0.0


# Main execution
if __name__ == '__main__':
    args = parse_args()

    if os.path.exists(args.fimo_in):
        df_motif = pd.read_csv(args.fimo_in, sep='\t', on_bad_lines='skip')
    else:
        logging.error(f"Motif site FIMO file {args.fimo_in} does not exist. Exiting.")
        sys.exit(1)

    if os.path.exists(args.narrowPeak_in):
        chip_peak_grs = pr.read_bed(args.narrowPeak_in)
    else:
        logging.error(f"ChIP-Seq narrow peak bed file {args.narrowPeak_in} does not exist. Exiting.")
        sys.exit(1)

    if os.path.exists(args.bigwig_in):
        bw = pyBigWig.open(args.bigwig_in)
    else:
        logging.error(f"Bigwig file {args.bigwig_in} does not exist. Exiting.")
        sys.exit(1)

    if len(df_motif) >= 3:
        df_motif = df_motif.drop(columns=['motif_alt_id'])
        df_motif = df_motif.dropna(axis=0)
        df_motif['start'] = df_motif['start'].astype(int)
        df_motif['stop'] = df_motif['stop'].astype(int)
        df_motif = df_motif[df_motif['sequence_name'].isin(chip_peak_grs.Chromosome.unique())]
        df_motif['fimo_pVal'] = -np.log10(df_motif['p-value'])

        motif_match_grs = pr.from_dict({
            'Chromosome': df_motif['sequence_name'],
            'Start': df_motif['start'],
            'End': df_motif['stop'],
            'Name': args.TF_name,
            'Score': df_motif['score'],
            'Strand': df_motif['strand'],
            'fimo_pVal': df_motif['fimo_pVal']
        }).sort()

        logging.info("Overlapping motifs with ChIP-seq narrow peaks.")
        motif_tp_grs = motif_match_grs.overlap(chip_peak_grs)
        motif_tn_grs = motif_match_grs.overlap(chip_peak_grs, invert=True)

        df_active = motif_tp_grs.join(chip_peak_grs, how="left").df
        df_inactive = motif_tn_grs.join(chip_peak_grs, how="left").df

        for df, motif_type in zip([df_active, df_inactive], ['Active', 'Inactive']):
            df.rename(columns={
                'Chromosome': 'chr', 'Start': 'start', 'End': 'end', 'Name': 'TF_name',
                'Score': 'fimo_score', 'Strand': 'strand', 'ThickStart': 'narrowPeak_signalVal',
                'ItemRGB': 'narrowPeak_qVal'
            }, inplace=True)
            df['motif_type'] = motif_type

        # filter motifs by fimo and chipseq thresholds
        fimo_pVal_thres = -np.log10(args.fimo_pVal_thres)
        chipseq_qVal_thres = -np.log10(args.chipseq_qVal_thres)
        df_active = df_active.loc[(df_active['fimo_pVal'] >= fimo_pVal_thres) & (df_active['narrowPeak_qVal'] > chipseq_qVal_thres)].copy()
        df_inactive = df_inactive.loc[(df_inactive['fimo_pVal'] >= fimo_pVal_thres) & (df_inactive['narrowPeak_qVal'] < 0)].copy()

        df_final = pd.concat([df_active, df_inactive], ignore_index=True)
        df_final.drop_duplicates(inplace=True, ignore_index=True)

        # Calculate mean ChIP-seq signal from bigwig
        logging.info("Calculating mean ChIP-seq signal values from bigwig file.")
        df_final['mean_signalVal'] = df_final.apply(
            lambda row: calculate_mean_signal(bw, row['chr'], row['start'], row['end']), axis=1)
        bw.close()

        # Save final bed file (compressed if ends with .gz)
        cols = ['TF_name', 'chr', 'start', 'end', 'strand',
                'fimo_score', 'fimo_pVal', 'motif_type', 
                'narrowPeak_signalVal', 'narrowPeak_qVal', 
                'mean_signalVal']

        if args.motif_out.endswith('.gz'):
            df_final[cols].to_csv(args.motif_out, index=False, header=True, compression='gzip')
        else:
            df_final[cols].to_csv(args.motif_out, index=False, header=True)

        logging.info(f"Motif preprocessing completed. Output saved to {args.motif_out}")
    else:
        logging.info(f"There are less than 3 motif sites. Exiting.")




