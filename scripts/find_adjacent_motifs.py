import os
import argparse
import numpy as np
import pandas as pd
import pyranges as pr
from access_v2_util import *
import logging


logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

def parse_args():
    parser = argparse.ArgumentParser(
        description='Co-binding analysis with defined labels.',
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Required parameters
    parser.add_argument('motifDir', 
                        type=str, 
                        default=None,
                        help=('Path to motif file directory. \n'
                              'Default: None'))

    parser.add_argument('cell_type', 
                        type=str, 
                        default=None,
                        help=('TF cell type. \n'
                              'Default: None'))

    parser.add_argument('TF_name', 
                        type=str, 
                        default=None,
                        help=('TF name. \n'
                              'Default: None'))

    parser.add_argument('outDir',
                        type=str,
                        default=None,
                        help=('Output directory for adjacent motif pairs. \n'
                              'Default: None'))

    parser.add_argument('--min_dist',
                        type=int,
                        default=1,
                        help=('Minimum distance between motif centers to be considered in proximity. \n'
                              'Default: 1'))
    
    parser.add_argument('--max_dist',
                        type=int,
                        default=100,
                        help=('Maximum distance between motif centers to be considered in proximity. \n'
                              'Default: 100'))
    
    return parser.parse_args()

# load arguments
args = parse_args()
motifDir = args.motifDir
cell_type = args.cell_type
TF_name = args.TF_name
outDir = args.outDir
min_dist = args.min_dist
max_dist = args.max_dist

selected_cols = [
    'TF_name', 'chr', 'start', 'end', 'strand', 'center', 
    'fimo_score', 'fimo_pVal', 'narrowPeak_signalVal', 'narrowPeak_qVal', 'mean_signalVal'
]

# summarize motifs in motifDir into data frame
fnames = os.listdir(motifDir)
df_motifs_summary = pd.DataFrame([fname.replace('.motifs.csv.gz', '').split('_') for fname in fnames if fname.endswith('.motifs.csv.gz')], columns=['cell_type', 'TF', 'experiment_id', 'motif_str'])
df_motifs_summary = df_motifs_summary.loc[df_motifs_summary['cell_type'] == cell_type].copy()

# load main motif bed file
row_TF1 = df_motifs_summary.loc[df_motifs_summary['TF'] == TF_name].iloc[0]
motif1_path = f'{motifDir}/{row_TF1['cell_type']}_{row_TF1['TF']}_{row_TF1['experiment_id']}_{row_TF1['motif_str']}.motifs.csv.gz'
df_motif1 = pd.read_csv(motif1_path).drop_duplicates()
df_motif1 = get_flank_pos(df_motif1)
df_motif1_active = df_motif1.loc[df_motif1['motif_type'] == 'Active'].copy()
df_motif1_active[['Start', 'End', 'Chromosome', 'Strand']] = df_motif1_active[['start', 'end', 'chr', 'strand']]
pr1 = pr.PyRanges(df_motif1_active)

## find active motif1 and active motif2 loci pairs in proximity for motif1 TFs
df_valid_loci_pairs_all = pd.DataFrame()
logging.info(f'Searching for adjacent loci pairs between {TF_name} and {len(df_motifs_summary)} other {cell_type} TFs ...')
for index, row_TF2 in df_motifs_summary.iterrows():
    # load pairing motif bed file
    motif2_path = f'{motifDir}/{row_TF2['cell_type']}_{row_TF2['TF']}_{row_TF2['experiment_id']}_{row_TF2['motif_str']}.motifs.csv.gz'
    df_motif2 = pd.read_csv(motif2_path).drop_duplicates()
    df_motif2 = get_flank_pos(df_motif2)
    df_motif2_active = df_motif2.loc[df_motif2['motif_type'] == 'Active'].copy()
    df_motif2_active[['Start', 'End', 'Chromosome', 'Strand']] = df_motif2_active[['start', 'end', 'chr', 'strand']]
    pr2 = pr.PyRanges(df_motif2_active)

    # find locis pairs in proximity
    loci_pairs = pr1.join(pr2, strandedness=False, slack=max_dist)
    if len(loci_pairs):
        df_loci_pairs = loci_pairs.df
        df_loci_pairs = df_loci_pairs[selected_cols + [x+'_b' for x in selected_cols]]

        # filter adjacent motif pairs by distance
        df_loci_pairs['center_dist_abs'] = abs(df_loci_pairs['center'] - df_loci_pairs['center_b'])
        df_valid_loci_pairs = df_loci_pairs.loc[df_loci_pairs['center_dist_abs'].between(min_dist, max_dist)].copy()
        logging.info(f'Found {len(df_valid_loci_pairs)} {TF_name} - {row_TF2['TF']} adjacent loci pairs.')

        df_valid_loci_pairs_all = pd.concat([df_valid_loci_pairs_all, df_valid_loci_pairs], ignore_index=True)

# save all adjacent motif pairs
df_valid_loci_pairs_all.drop_duplicates(inplace=True, ignore_index=True)
logging.info(f'Found {len(df_valid_loci_pairs_all)} loci pairs in proximity for {TF_name} motifs.')
df_valid_loci_pairs_all.to_csv(f'{outDir}/{cell_type}_{TF_name}.adjacent_motifs.csv.gz', index=False, compression='gzip')




