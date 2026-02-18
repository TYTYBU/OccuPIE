import os
import sys
import argparse
import pandas as pd
import numpy as np
import pysam
import logging
import glob
from access_v2_util import motif_row_2_base_channel, get_edit_type, oneHotMat_2_edit_frac
import ast
import tensorflow as tf
import pickle

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

def duplex_read_2_edits(duplex_read, TF_center, flank_len, motif_strand,
                        allele_pos_0based, allele_ref, allele_alt,
                        edit_types):
    """Compute edits for a duplex read. Excludes allele-defining mutation from edit identification.
    edit_types: list of (ref,alt) pairs to count, e.g. [('C','T')] for C2T or [('G','A')] for G2A."""
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len
    edits = [0] * (flank_len * 2 + 1)
    mutations = duplex_read['mutations']

    for chrom_m, pos_m, ref_m, alt_m in mutations:
        pos_0based = pos_m - 1 if pos_m >= 1 else pos_m
        if (pos_0based, ref_m, alt_m) == (allele_pos_0based, allele_ref, allele_alt):
            continue
        if (ref_m, alt_m) not in edit_types:
            continue
        if motif_strand == '+':
            i = pos_0based - flank_start
        else:
            i = flank_end - pos_0based
        if 0 <= i <= flank_len * 2:
            edits[i] = 1
    return edits


def duplex_read_2_covs(duplex_read, TF_center, flank_len, motif_strand,
                      fasta=None, chrom=None, editable_pos_only=False, editable_bases=['C', 'G']):
    """Compute coverage for a duplex read. Uses start/end for coverage.
    When editable_pos_only=True, only marks positions where the reference base is in editable_bases
    (e.g. C or G). Requires fasta and chrom to fetch the reference sequence."""
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len
    covs = [0] * (flank_len * 2 + 1)
    start, end = duplex_read['start'], duplex_read['end']

    if motif_strand == '+':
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
                if motif_strand == '+':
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


def duplex_read_2_edit_channel(duplex_read, TF_center, flank_len, motif_strand,
                               allele_pos_0based, allele_ref, allele_alt):
    """One-hot edit channel for duplex read. Excludes allele-defining mutation.
    Channel 0: C2T edits. Channel 1: G2A edits.
    On minus strand, ref/alt are reverse-complemented to match motif_row_2_base_channel convention."""
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len
    edit_channel = [[0] * (flank_len * 2 + 1) for _ in range(2)]  # [0]=C2T, [1]=G2A
    rc_dict = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

    for chrom_m, pos_m, ref_m, alt_m in duplex_read['mutations']:
        pos_0based = pos_m - 1 if pos_m >= 1 else pos_m
        if (pos_0based, ref_m, alt_m) == (allele_pos_0based, allele_ref, allele_alt):
            continue
        if motif_strand == '-':
            ref_rc, alt_rc = rc_dict.get(ref_m, ref_m), rc_dict.get(alt_m, alt_m)
        else:
            ref_rc, alt_rc = ref_m, alt_m
        if motif_strand == '+':
            i = pos_0based - flank_start
        else:
            i = flank_end - pos_0based
        if 0 <= i <= flank_len * 2:
            if ref_rc == 'C' and alt_rc == 'T':
                edit_channel[0][i] = 1   # channel 0: C2T
            elif ref_rc == 'G' and alt_rc == 'A':
                edit_channel[1][i] = 1   # channel 1: G2A
    return edit_channel


def covs_frac_in_range(covs, relative_pos_list, flank_len, verbose=False):
    n = len(covs)
    if n == 0:
        return float('nan')
    idx_list = [min(max(i + flank_len, 0), n - 1) for i in relative_pos_list]
    covs_in_range = [covs[i] for i in idx_list]
    if verbose:
        print(covs_in_range)
    if len(covs_in_range):
        return np.mean(covs_in_range)
    return float('nan')


def prepare_df_reads_3readType_duplex(df_reads, row, flank_len=150,
                                      center_trough_pos_list=None,
                                      center_trough_covs_frac_thres=0.5,
                                      allele_pos_0based=None, allele_ref=None, allele_alt=None,
                                      fasta=None):
    """Duplex version of prepare_df_reads_3readType. df_reads has 'reads' as list of duplex_read dicts.
    fasta is required for editable_C_covs and editable_G_covs (reference sequence lookup)."""
    if center_trough_pos_list is None:
        center_trough_pos_list = list(range(-10, 11))
    chrom = row['chr']
    TF_center = row['center']
    strand = row['strand']
    df_reads = df_reads.copy()
    df_reads['chr'] = chrom
    df_reads['center'] = TF_center
    df_reads['strand'] = strand

    df_reads['C2T_edits'] = df_reads.apply(
        lambda r: duplex_read_2_edits(r['reads'], TF_center, flank_len, strand,
                                     allele_pos_0based, allele_ref, allele_alt,
                                     edit_types=[('C', 'T')]), axis=1)
    df_reads['G2A_edits'] = df_reads.apply(
        lambda r: duplex_read_2_edits(r['reads'], TF_center, flank_len, strand,
                                     allele_pos_0based, allele_ref, allele_alt,
                                     edit_types=[('G', 'A')]), axis=1)
    df_reads['read_edit_type'] = df_reads.apply(
        lambda r: get_edit_type(sum(r['C2T_edits']), sum(r['G2A_edits'])), axis=1)
    df_reads['edits'] = df_reads.apply(
        lambda r: r['C2T_edits'] if r['read_edit_type'] == 'C2T_dominant' else
        r['G2A_edits'] if r['read_edit_type'] == 'G2A_dominant' else
        [x + y for x, y in zip(r['C2T_edits'], r['G2A_edits'])], axis=1)

    df_reads['covs'] = df_reads.apply(
        lambda r: duplex_read_2_covs(r['reads'], r['center'], flank_len, strand), axis=1)
    df_reads['editable_C_covs'] = df_reads.apply(
        lambda r: duplex_read_2_covs(r['reads'], r['center'], flank_len, strand,
                                     fasta=fasta, chrom=chrom, editable_pos_only=True, editable_bases=['C']), axis=1)
    df_reads['editable_G_covs'] = df_reads.apply(
        lambda r: duplex_read_2_covs(r['reads'], r['center'], flank_len, strand,
                                     fasta=fasta, chrom=chrom, editable_pos_only=True, editable_bases=['G']), axis=1)
    df_reads['editable_covs'] = df_reads.apply(
        lambda r: r['editable_C_covs'] if r['read_edit_type'] == 'C2T_dominant' else
        r['editable_G_covs'] if r['read_edit_type'] == 'G2A_dominant' else
        [x + y for x, y in zip(r['editable_C_covs'], r['editable_G_covs'])], axis=1)

    df_reads['center_trough_covs_frac'] = df_reads['covs'].apply(
        lambda x: covs_frac_in_range(x, center_trough_pos_list, flank_len))
    df_reads = df_reads.loc[(df_reads['center_trough_covs_frac'] >= center_trough_covs_frac_thres)]
    return df_reads


def df_reads_2_oneHotMat_duplex(fasta, row, df_reads, flank_len=150, np_array=True,
                                allele_pos_0based=None, allele_ref=None, allele_alt=None):
    """Duplex version of df_reads_2_oneHotMat."""
    TF_center = row['center']
    strand = row['strand']
    base_channel = motif_row_2_base_channel(fasta, row, flank_len)
    oneHotMat = []

    def make_onehot(r):
        edit_ch = duplex_read_2_edit_channel(r['reads'], TF_center, flank_len, strand,
                                           allele_pos_0based, allele_ref, allele_alt)
        return base_channel + [r['covs']] + edit_ch

    df_reads = df_reads.copy()
    df_reads['oneHotMat_all'] = df_reads.apply(make_onehot, axis=1)
    oneHotMat = df_reads['oneHotMat_all'].tolist()

    if np_array:
        return np.array(oneHotMat)
    return oneHotMat


def load_duplex_csv_for_loci(duplex_dir, genomic_loci):
    """Load duplex CSV for genomic_loci (chrom:pos). File pattern: *.chrom_pos_pos.csv.gz"""
    parts = str(genomic_loci).split(':')
    if len(parts) < 2:
        return None
    chrom, pos = parts[0], parts[1]
    try:
        pos = int(pos)
    except ValueError:
        return None
    for suffix in ['.csv.gz', '.csv']:
        pattern = os.path.join(duplex_dir, f'*{chrom}_{pos}_{pos}{suffix}')
        files = glob.glob(pattern)
        if files:
            path = files[0]
            if path.endswith('.gz'):
                df = pd.read_csv(path, compression='gzip')
            else:
                df = pd.read_csv(path)
            if 'chrom' not in df.columns and 'chr' in df.columns:
                df = df.rename(columns={'chr': 'chrom'})
            return df
    return None

def expected_mutation_types(pos, ref, alt):
    """
    Given a position (pos) and reference (ref) and alternate (alt) alleles,
    return a list of expected mutation strings (or lists of strings) that would
    define the allele change for duplex sequencing. The list includes 'no_mut' for
    cases where no mutation is expected, or specific mutation patterns as required
    by allelic context.
    """
    ref, alt = str(ref).upper(), str(alt).upper()
    if ref not in ('A', 'T', 'G', 'C') or alt not in ('A', 'T', 'G', 'C'):
        return []
    if ref == 'A':
        if alt == 'A':
            return ['no_mut']
        elif alt == 'T':
            return [f'{pos}:A:T:2']
        elif alt == 'G':
            return [f'{pos}:A:G:2', f'{pos}:A:G:1']
        elif alt == 'C':
            return [f'{pos}:A:C:2', [f'{pos}:A:C:1', f'{pos}:A:T:1']]
    elif ref == 'T':
        if alt == 'A':
            return [f'{pos}:T:A:2']
        elif alt == 'T':
            return ['no_mut']
        elif alt == 'G':
            return [f'{pos}:T:G:2', [f'{pos}:T:G:1', f'{pos}:T:A:1']]
        elif alt == 'C':
            return [f'{pos}:T:C:2', f'{pos}:T:C:1']
    elif ref == 'G':
        if alt == 'A':
            return [f'{pos}:G:A:2']
        elif alt == 'T':
            return [f'{pos}:G:T:2']
        elif alt == 'G':
            return ['no_mut', f'{pos}:G:A:1']
        elif alt == 'C':
            return [f'{pos}:G:C:2', [f'{pos}:G:C:1', f'{pos}:G:T:1']]
    elif ref == 'C':
        if alt == 'A':
            return [f'{pos}:C:A:2']
        elif alt == 'T':
            return [f'{pos}:C:T:2']
        elif alt == 'G':
            return [f'{pos}:C:G:2', [f'{pos}:C:G:1', f'{pos}:C:A:1']]
        elif alt == 'C':
            return ['no_mut', f'{pos}:C:T:1']
    return []

def parse_duplex_mutations(mut_str, chrom):
    """
    Parses a single duplex mutation string (format: 'pos:ref:alt:allele_ct') into a tuple.
    Returns (chrom, pos, ref, alt) if parsing is successful, otherwise returns None.
    """
    out = None
    parts = str(mut_str).strip().split(':')
    if len(parts) >= 4:
        try:
            pos_m = int(parts[0])
            ref_m, alt_m = parts[1].upper(), parts[2].upper()
            out = (chrom, pos_m, ref_m, alt_m)
        except (ValueError, AttributeError):
            pass
    return out

def get_allele_reads_from_duplex(df_duplex, chrom, pos, ref, alt):
    """
    Filters duplex reads that contain the expected allele-defining mutation(s) for a given chrom:pos:ref:alt,
    removing those mutations from the returned read, and returns a DataFrame of such reads.
    """
    pos_int = int(pos)
    pos_str = str(pos)
    expected_muts = expected_mutation_types(pos_int, ref, alt)
    if not expected_muts:
        return pd.DataFrame(columns=['names', 'reads'])

    rows = []
    for idx, r in df_duplex.iterrows():
        raw_muts = r.get('mutations', '')
        if pd.isna(raw_muts) or raw_muts is None:
            raw_muts = ''
        muts = [m.strip() for m in str(raw_muts).split('|') if m.strip()]
        for expected_mut in expected_muts:
            if isinstance(expected_mut, list):
                if all([sub_expected_mut in muts for sub_expected_mut in expected_mut]):
                    muts_filtered = [mut for mut in muts if mut not in expected_mut]
                    muts_out = [x for x in (parse_duplex_mutations(mut, chrom) for mut in muts_filtered) if x is not None]
                    rows.append({
                        'names': f"{r['chrom']}_{r['start']}_{r['end']}_{idx}",
                        'reads': {
                            'start': int(r['start']),
                            'end': int(r['end']),
                            'mutations': muts_out
                        }
                    })
            elif expected_mut == 'no_mut':
                if not any(mut.startswith(pos_str + ':') for mut in muts):
                    muts_out = [x for x in (parse_duplex_mutations(mut, chrom) for mut in muts) if x is not None]
                    rows.append({
                        'names': f"{r['chrom']}_{r['start']}_{r['end']}_{idx}",
                        'reads': {
                            'start': int(r['start']),
                            'end': int(r['end']),
                            'mutations': muts_out
                        }
                    })  
            else:
                if expected_mut in muts:
                    muts_filtered = [mut for mut in muts if mut != expected_mut]
                    muts_out = [x for x in (parse_duplex_mutations(mut, chrom) for mut in muts_filtered) if x is not None]
                    rows.append({
                        'names': f"{r['chrom']}_{r['start']}_{r['end']}_{idx}",
                        'reads': {
                            'start': int(r['start']),
                            'end': int(r['end']),
                            'mutations': muts_out
                        }
                    })
                    
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['names', 'reads'])


def motif_row_2_df_reads_2_oneHotMat_allelic_duplex(duplex_dir, fasta, row,
                                                     center_trough_pos_list,
                                                     center_trough_covs_frac_thres=0.5,
                                                     flank_len=150):
    """Duplex-seq version: use duplex CSV files instead of BAM."""
    chrom = row['chrom']
    pos = row['pos']
    ref = row['ref']
    alt = row['alt']
    genomic_loci = row.get('genomic_loci', f"{chrom}:{pos}")
    allele_pos_0based = int(pos) - 1

    df_duplex = load_duplex_csv_for_loci(duplex_dir, genomic_loci)
    if df_duplex is None or len(df_duplex) == 0:
        return None

    df_reads = get_allele_reads_from_duplex(df_duplex, chrom, pos, ref, alt)
    if len(df_reads) == 0:
        return None

    row['chr'] = chrom
    row['center'] = int((row['start'] + row['end']) / 2) if row['strand'] == '+' else int((row['start'] + row['end']) / 2 + 0.5)

    df_reads = prepare_df_reads_3readType_duplex(
        df_reads, row, flank_len, center_trough_pos_list, center_trough_covs_frac_thres,
        allele_pos_0based=allele_pos_0based, allele_ref=ref.upper(), allele_alt=alt.upper(),
        fasta=fasta)
    if len(df_reads) == 0:
        return None

    oneHotMat = df_reads_2_oneHotMat_duplex(
        fasta, row, df_reads, flank_len=flank_len,
        allele_pos_0based=allele_pos_0based, allele_ref=ref.upper(), allele_alt=alt.upper())
    return oneHotMat


def parse_args():
    parser = argparse.ArgumentParser(
        description='This script calculates TF motif features and then use the TF specific features to label reads from bound (active) motifs into bound, unbound and recently bound. ',
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Required parameters
    parser.add_argument('duplexDir', 
                        type=str, 
                        default=None,
                        help=('Directory containing duplex CSV files (output of duplex_seq_to_twin_csv --csv_out). \n'
                              'File pattern: *.chrom_pos_pos.csv.gz \n'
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

    parser.add_argument('--edit_frac_out',
                        type=str,
                        default=None,
                        metavar='PATH',
                        help=('Optional path for the output edit fraction data frame (.csv or .csv.gz). '
                              'If set, the script also writes an edit fraction line plot using the same path prefix (e.g. PATH prefix + .pdf).'))

    return parser.parse_args()


# load arguments
args = parse_args()

duplex_dir = args.duplexDir
fasta_path = args.fastaFile
allele_in = args.allele_in
feature_path = args.feature_in
pkl_path = args.model_in
out_path = args.pred_out
flank_len = args.flank_len
read_ct_thres = args.read_ct_thres
edit_frac_out = args.edit_frac_out
do_edit_frac = (edit_frac_out is not None)


# load feature file
if not os.path.exists(feature_path):
    logging.error(f'Feature file {feature_path} not found!')
    sys.exit(1)

logging.info(f'Loading motif features from {feature_path}')
df_motif_features = pd.read_csv(feature_path)
if len(df_motif_features) == 0:
    logging.error('Feature file is empty.')
    sys.exit(1)
df_motif_features['center_pos_list'] = df_motif_features['center_pos_list'].apply(lambda x: ast.literal_eval(x))
center_trough_pos_list = df_motif_features['center_pos_list'][0]

# load models
if not os.path.exists(pkl_path):
    logging.error(f'Model file {pkl_path} not found!')
    sys.exit(1)

logging.info(f'Loading 3-state model from {pkl_path} ...')
with open(pkl_path, 'rb') as file:
    models_dict = pickle.load(file)
if 'all_channel' not in models_dict:
    logging.error("Model dictionary must contain key 'all_channel'.")
    sys.exit(1)

# load duplex directory
if not os.path.isdir(duplex_dir):
    logging.error(f'Duplex directory {duplex_dir} not found!')
    sys.exit(1)

logging.info(f'Using duplex CSV files from {duplex_dir}')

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

# Optional: accumulators for edit fraction by allele (high/low ATAC) and occupancy class
read_type_list = ['unbound', 'bound', 'recently bound']
if do_edit_frac:
    # Structure: by allele_score_label -> by class (0,1,2) -> list of (read_emb, motif_id_list)
    # We accumulate: emb lists per (label, class), and base list per label (shared across classes for same alleles)
    high_emb_by_class = [[], [], []]
    high_motif_ids_by_class = [[], [], []]
    high_base_list = []
    low_emb_by_class = [[], [], []]
    low_motif_ids_by_class = [[], [], []]
    low_base_list = []

# use model to predict read type probabilities for each allele
logging.info(f'Predicting read types for each allele ...')

ct = 0
df_read_type_frac = pd.DataFrame()
for index, row in df_alleles.iterrows():
    ct += 1
    if ct % 1000 == 0:
        logging.info(f'Processed {ct} alleles.')

    oneHotMat_row = motif_row_2_df_reads_2_oneHotMat_allelic_duplex(duplex_dir, fasta, row, center_trough_pos_list, flank_len=flank_len)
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
    df_temp3['allele_score_label'] = row['allele_score_label']
    df_temp3['genomic_loci'] = row['genomic_loci']
    df_temp3['variant_id'] = row['variant_id']
    df_temp3['TF_motif_id'] = row['TF_motif_id']
    df_temp3['read_ct'] = read_ct
    df_read_type_frac = pd.concat([df_read_type_frac, df_temp3], ignore_index=True)

    # Accumulate read embeddings by allele (high/low) and class for edit fraction
    if do_edit_frac:
        # oneHotMat_row shape: (n_reads, 7, L); channels 0:4 = base (A,T,G,C), 4:7 = covs, C2T, G2A
        read_emb = oneHotMat_row[:, 4:7, :]
        base_channel = oneHotMat_row[0, 0:4, :].astype(np.float64)
        allele_label = row['allele_score_label']

        if allele_label == 'high_ATAC' or (isinstance(allele_label, str) and 'high' in allele_label.lower()):
            motif_idx = len(high_base_list)
            high_base_list.append(base_channel)
            for k in range(3):
                mask = (pred_classes == k)
                n_k = np.sum(mask)
                if n_k > 0:
                    high_emb_by_class[k].append(read_emb[mask])
                    high_motif_ids_by_class[k].append(np.full(n_k, motif_idx))
        else:
            motif_idx = len(low_base_list)
            low_base_list.append(base_channel)
            for k in range(3):
                mask = (pred_classes == k)
                n_k = np.sum(mask)
                if n_k > 0:
                    low_emb_by_class[k].append(read_emb[mask])
                    low_motif_ids_by_class[k].append(np.full(n_k, motif_idx))
    
# save read type prediction
logging.info(f'Saving read type prediction to {out_path}')
if out_path.endswith('.gz'):
    df_read_type_frac.to_csv(out_path, index=False, compression='gzip')
else:
    df_read_type_frac.to_csv(out_path, index=False)

# Edit fraction: build stacked arrays, compute edit_frac per (allele_label, class), save CSV and plot
if do_edit_frac:
    from plotnine import *

    def _build_edit_frac_df(emb_by_class, motif_ids_by_class, base_list, allele_score_label):
        if not base_list:
            return pd.DataFrame()
        motif_base_oneHotMat = np.stack(base_list, axis=0)
        df_list = []
        for k in range(3):
            if not emb_by_class[k]:
                continue
            read_emb_stack = np.concatenate(emb_by_class[k], axis=0)
            read_motif_ids = np.concatenate(motif_ids_by_class[k], axis=0)
            df_ef = oneHotMat_2_edit_frac(read_emb_stack, read_motif_ids, motif_base_oneHotMat)
            df_ef['edit_frac'] = df_ef['edit_frac'].fillna(0) # fill nan with 0
            df_ef['occupancy_class'] = read_type_list[k]
            df_ef['allele_score_label'] = allele_score_label
            df_list.append(df_ef)
        if not df_list:
            return pd.DataFrame()
        return pd.concat(df_list, ignore_index=True)

    df_edit_frac_high = _build_edit_frac_df(high_emb_by_class, high_motif_ids_by_class, high_base_list, 'ATAC score high')
    df_edit_frac_low = _build_edit_frac_df(low_emb_by_class, low_motif_ids_by_class, low_base_list, 'ATAC score low')
    df_edit_frac_all = pd.concat([df_edit_frac_high, df_edit_frac_low], ignore_index=True)
    # Ensure occupancy_class uses same labels as read_type (unbound, bound, recently bound), not 0/1/2
    df_edit_frac_all['occupancy_class'] = pd.Categorical(
        df_edit_frac_all['occupancy_class'].astype(str),
        categories=read_type_list,
        ordered=True
    )

    if len(df_edit_frac_all) == 0:
        logging.warning('No edit fraction data accumulated (no reads per class/allele). Skipping edit_frac CSV and plot.')
    else:
        if edit_frac_out.endswith('.csv.gz'):
            edit_frac_base = edit_frac_out.replace('.csv.gz', '')
        elif edit_frac_out.endswith('.gz') or edit_frac_out.endswith('.csv'):
            edit_frac_base = edit_frac_out.rsplit('.', 1)[0]
        else:
            edit_frac_base = edit_frac_out
        edit_frac_plot = f"{edit_frac_base}.pdf"

        logging.info(f'Saving edit fraction table to {edit_frac_out}')
        df_edit_frac_all = df_edit_frac_all.replace([np.inf, -np.inf], np.nan) # replace inf and -inf with nan
        if edit_frac_out.endswith('.gz'):
            df_edit_frac_all.to_csv(edit_frac_out, index=False, compression='gzip')
        else:
            df_edit_frac_all.to_csv(edit_frac_out, index=False)

        logging.info(f'Drawing edit fraction plot to {edit_frac_plot}')
        plt = (
            ggplot(df_edit_frac_all, aes(x='relative_pos', y='edit_frac', color='occupancy_class')) + 
            geom_line(size=0.5, alpha=0.5) + 
            scale_color_manual(values=['red', 'blue', 'green']) +
            facet_wrap('~ allele_score_label', nrow=1) +
            labs(x='Relative position (to motif center)', y='Edit fraction', color='Occupancy class') +
            theme_light() +
            theme(axis_title=element_text(size=12), strip_text=element_text(size=11))
        )
        plt.save(edit_frac_plot, width=10, height=4, dpi=150)
        logging.info('Done.')
