import os
import sys
import argparse
import pandas as pd
import numpy as np
import pysam
import logging
from tqdm import tqdm
from access_v2_util import *
import ast
import tensorflow as tf
import pickle

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

def parse_args():
    parser = argparse.ArgumentParser(
        description='This script calculates TF motif features and then use the TF specific features to label reads from bound (active) motifs into bound, unbound and recently bound. ',
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Required parameters
    parser.add_argument('bamFile', 
                        type=str, 
                        default=None,
                        help=('BAM file containing the aligned reads. \n'
                              'Default: None'))
    
    parser.add_argument('fastaFile', 
                        type=str, 
                        default=None,
                        help=('Indexed fasta file containing hg38 genome. \n'
                              'Default: None'))
    
    parser.add_argument('motif_in', 
                        type=str, 
                        default=None,
                        help=('Input motif site file in csv format. \n'
                              'Default: None'))
    
    parser.add_argument('feature_in', 
                        type=str, 
                        default=None,
                        help=('Input motif feature file in csv format. \n'
                              'Default: None'))
    
    parser.add_argument('model_in',
                        type=str,
                        default=None,
                        help=('Input model dictionary in pickle format. \n'
                              'Default: None'))
    
    parser.add_argument('pred_out',
                        type=str,
                        default=None,
                        help=('Output model prediction in csv format. \n'
                              'Default: None'))

    parser.add_argument('--flank_len',
                        type=int,
                        default=150,
                        help=('Length of the flanking region in one direction of the motif. \n'
                              'Default: 150'))
    
    parser.add_argument('--read_ct_thres',
                        type=int,
                        default=50,
                        help=('Minimum number of reads need to align to a motif. \n'
                              'Default: 50'))

    return parser.parse_args()


# load arguments
args = parse_args()

bam_path = args.bamFile
fasta_path = args.fastaFile
motif_in = args.motif_in
feature_path = args.feature_in
pkl_path = args.model_in
out_path = args.pred_out
flank_len = args.flank_len
read_ct_thres = args.read_ct_thres


# load feature file
if not os.path.exists(feature_path):
    logging.error(f'Feature file {feature_path} not found!')
    sys.exit(1)

logging.info(f'Loading motif features from {feature_path}')
df_motif_features = pd.read_csv(feature_path)
df_motif_features['center_pos_list'] = df_motif_features['center_pos_list'].apply(lambda x: ast.literal_eval(x))
center_trough_pos_list = df_motif_features['center_pos_list'][0]

# load models
if not os.path.exists(pkl_path):
    logging.error(f'Model file {pkl_path} not found!')
    sys.exit(1)

logging.info(f'Loading 3-state model from {pkl_path} ...')
with open(pkl_path, 'rb') as file:
    models_dict = pickle.load(file)

# load bam file
if not os.path.exists(bam_path):
    logging.error(f'BAM file {bam_path} not found!')
    sys.exit(1)

logging.info(f'Loading bam file from {bam_path}')
if not os.path.exists(bam_path + '.bai'):
    logging.info(f'Creating index for bam file.')
    pysam.index(bam_path)
bam = pysam.AlignmentFile(bam_path,'rb')

# load genome file
if not os.path.exists(fasta_path):
    logging.error(f'Fasta file {fasta_path} not found!')
    sys.exit(1)

logging.info(f'Loading genome from {fasta_path}')
if not os.path.exists(fasta_path + '.fai'):
    print("fasta file need to indexed first!")
    exit(1)
fasta = pysam.FastaFile(fasta_path)

# load motif bed file
if not os.path.exists(motif_in):
    logging.error(f'Motif site file {motif_in} not found!')
    sys.exit(1)

logging.info(f'Loading motif site file from {motif_in}')
df_motifs = pd.read_csv(motif_in)

# filter active motifs by read count
df_active = df_motifs.loc[df_motifs['motif_type'] == 'Active'].copy()
df_active.drop_duplicates(inplace=True, ignore_index=True)
df_active = get_flank_pos(df_active, flank_len)
df_active['motif_read_ct'] = df_active.apply(lambda row: motif_row_2_read_ct(bam, row, cover_center=True), axis=1)
df_active2 = df_active.loc[df_active['motif_read_ct']>=read_ct_thres].sort_values('motif_read_ct', ascending=False).copy()
logging.info(f'Active motifs: {len(df_active)}, Active motifs with read count > {read_ct_thres}: {len(df_active2)}')

# use model to predict read type probabilities for each motif
logging.info(f'Predicting read types for active motifs ...')
read_type_list = ['unbound', 'bound', 'recently bound']

ct = 0
df_read_type_frac = pd.DataFrame()
for index, row in df_active2.iterrows():
    ct += 1
    if ct % 1000 == 0:
        logging.info(f'Processed {ct} motifs.')

    oneHotMat_row = motif_row_2_df_reads_2_oneHotMat(bam, fasta, row, center_trough_pos_list, flank_len=flank_len)
    if oneHotMat_row is None:
        continue

    # use model to predict read type
    oneHotMat_conv = np.expand_dims(oneHotMat_row, axis=3)
    pred_probs = models_dict['all_channel'].predict(oneHotMat_conv, verbose=0)
    pred_classes = np.argmax(pred_probs, axis=1)
    mean_probs = np.mean(pred_probs, axis=0)

    uniq_value, value_ct = np.unique(pred_classes, return_counts=True)
    df_temp = pd.DataFrame({'read_type': [read_type_list[x] for x in uniq_value], 
                            'read_ct_predicted': value_ct, 
                            'read_frac_predicted': value_ct/np.sum(value_ct)})

    df_temp2 = pd.DataFrame({'read_type': read_type_list, 'read_frac_predicted_prob': mean_probs})
    df_temp3 = pd.merge(df_temp, df_temp2, how='outer', on='read_type')

    df_temp3['TF_name'] = row['TF_name']
    df_temp3['chr'] = row['chr']
    df_temp3['start'] = row['start']
    df_temp3['end'] = row['end']
    df_temp3['strand'] = row['strand']
    df_temp3['narrowPeak_signalVal'] = row['narrowPeak_signalVal']
    df_temp3['mean_signalVal'] = row['mean_signalVal']

    df_read_type_frac = pd.concat([df_read_type_frac, df_temp3], ignore_index=True)
    
# save read type prediction
logging.info(f'Saving read type prediction to {out_path}')
if out_path.endswith('.gz'):
    df_read_type_frac.to_csv(out_path, index=False, compression='gzip')
else:
    df_read_type_frac.to_csv(out_path, index=False)



















