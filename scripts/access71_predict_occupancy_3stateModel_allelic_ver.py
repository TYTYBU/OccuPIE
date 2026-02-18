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

def reads_with_base_at_pos(bam: pysam.AlignmentFile, chrom: str, pos: int, base: str):
    """Return reads covering (chrom, pos) whose read base equals `base`.

    Args:
        bam: Open pysam.AlignmentFile (BAM/CRAM).
        chrom: Reference name (e.g. "chr1").
        pos: 1-based reference coordinate.
        base: Expected base (A/C/G/T/N). case-insensitive.

    Returns:
        List[pysam.AlignedSegment]: reads whose aligned base at `pos` matches `base`.

    Notes:
        Uses pileup so the reference->query mapping is correct around indels.
        Deletions/refskips at `pos` are ignored.
    """
    if pos < 1:
        raise ValueError(f"pos must be 1-based and >= 1; got {pos}")
    if not base or len(base) != 1:
        raise ValueError(f"base must be a single character; got {base!r}")

    want = base.upper()
    pos0 = pos - 1
    out = []

    for col in bam.pileup(
        chrom,
        pos0,
        pos0 + 1,
        truncate=True,
        stepper="all",
        fastafile=getattr(bam, "reference_filename", None),
    ):
        if col.pos != pos0:
            continue
        for pr in col.pileups:
            if pr.is_del or pr.is_refskip:
                continue
            read = pr.alignment
            qpos = pr.query_position
            if qpos is None:
                continue
            b = read.query_sequence[qpos].upper()
            if b == want:
                out.append(read)
        break

    return out

def read_list_2_df_reads(read_list, row):
    r_names = []
    r_reads = []
    for read in read_list:
        read_name = read.query_name
        r_names.append(read_name)
        r_reads.append(read) 
    
    df_reads = pd.DataFrame({'names': r_names, 'reads': r_reads})
    return(df_reads)

def motif_row_2_df_reads_2_oneHotMat_allelic(bam, fasta, row, 
                                     center_trough_pos_list, center_trough_covs_frac_thres = 0.5,
                                     flank_len=150):

    chrom = row['chrom']
    pos = row['pos']
    alt = row['alt']

    # generate df_reads for each allele
    read_list = reads_with_base_at_pos(bam, chrom, pos, alt)
    r_names = []
    r_reads = []
    for read in read_list:
        read_name = read.query_name
        r_names.append(read_name)
        r_reads.append(read) 
    df_reads = pd.DataFrame({'names': r_names, 'reads': r_reads})

    # prepare row for running prepare_df_reads_3readType
    row['chr'] = chrom
    row['center'] = int((row['start']+row['end'])/2) if row['strand']=='+' else int((row['start']+row['end'])/2+0.5)
    
    oneHotMat = None
    if len(df_reads):
        df_reads = prepare_df_reads_3readType(df_reads, row, flank_len, center_trough_pos_list, center_trough_covs_frac_thres)
        if len(df_reads):
            # calculate one hot matrix for each read type
            oneHotMat = df_reads_2_oneHotMat(fasta, row, df_reads, flank_len=flank_len)
    return(oneHotMat)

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
    
    parser.add_argument('allele_in', 
                        type=str, 
                        default=None,
                        help=('Input allelic file in csv format. \n'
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
allele_in = args.allele_in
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

# load allele file
if not os.path.exists(allele_in):
    logging.error(f'Allele file {allele_in} not found!')
    sys.exit(1)

logging.info(f'Loading allele file from {allele_in}')
df_alleles = pd.read_csv(allele_in)

# use model to predict read type probabilities for each allele
logging.info(f'Predicting read types for each allele ...')
read_type_list = ['unbound', 'bound', 'recently bound']

ct = 0
df_read_type_frac = pd.DataFrame()
for index, row in df_alleles.iterrows():
    ct += 1
    if ct % 1000 == 0:
        logging.info(f'Processed {ct} alleles.')

    oneHotMat_row = motif_row_2_df_reads_2_oneHotMat_allelic(bam, fasta, row, center_trough_pos_list, flank_len=flank_len)
    if oneHotMat_row is None:
        read_ct = 0
        continue
    else:
        read_ct = len(oneHotMat_row)
    if read_ct < read_ct_thres:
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
    df_temp3['allele_score_label'] = row['allele_score_label']
    df_temp3['allele_score_diff_perc'] = row['allele_score_diff_perc']
    df_temp3['genomic_loci'] = row['genomic_loci']
    df_temp3['variant_id'] = row['variant_id']
    df_temp3['TF_motif_id'] = row['TF_motif_id']
    df_temp3['read_ct'] = read_ct

    df_read_type_frac = pd.concat([df_read_type_frac, df_temp3], ignore_index=True)
    
# save read type prediction
logging.info(f'Saving read type prediction to {out_path}')
if out_path.endswith('.gz'):
    df_read_type_frac.to_csv(out_path, index=False, compression='gzip')
else:
    df_read_type_frac.to_csv(out_path, index=False)



















