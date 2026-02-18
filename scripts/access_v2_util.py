import pandas as pd
import numpy as np
from Bio.Seq import Seq
import pysam
from tqdm import tqdm
import tensorflow as tf
from scipy.stats import spearmanr, pearsonr
import ast
from scipy.fftpack import fft

def get_flank_pos(df, flank_len=300):
    df['center'] = df.apply(lambda row: int((row['start']+row['end'])/2) if row['strand']=='+' else int((row['start']+row['end'])/2+0.5), axis=1)
    df['flank_start'] = df['center'] - flank_len
    df['flank_end'] = df['center'] + flank_len
    return(df)

def motif_row_2_read_ct(bam, row, cover_center=False):
    chr = row['chr']
    flank_start = row['flank_start']
    flank_end = row['flank_end']
    TF_center = row['center']

    read_ct = 0
    for read in bam.fetch(chr, flank_start, flank_end):
        if cover_center:
            if read.reference_start <= TF_center < read.reference_end:
                read_ct += 1
        else:        
            read_ct += 1   
    return(read_ct)

def motif_row_2_df_reads(bam, row):
    chr = row['chr']
    flank_start = row['flank_start']
    flank_end = row['flank_end']

    r_names = []
    r_reads = []
    for read in bam.fetch(chr, flank_start, flank_end):
        read_name = read.query_name
        r_names.append(read_name)
        r_reads.append(read) 
    
    df_reads = pd.DataFrame({'names': r_names, 'reads': r_reads})
    return(df_reads)

def read2edits(read, TF_center, flank_len, motif_strand, edit_types = ['C2T', 'G2A'], penalize_non_edit=False):
    edit_types = [x.split('2') for x in edit_types]
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len

    # for a given read, mark edited bases as 1 and non-edited bases as 0
    # output as a list for the flanking region
    aligned_pairs = read.get_aligned_pairs(with_seq=True, matches_only=True)
    q_seq = read.query_sequence.upper()
    edits = [0] * (flank_len*2+1)

    for q_pos, r_pos, ref in aligned_pairs:
        ref = ref.upper()
        if motif_strand == '+':
            i = r_pos - flank_start
        else:
            i = flank_end - r_pos

        if (i >= 0) and (i <= flank_len*2):
            alt = q_seq[q_pos]
            
            for ref2,alt2 in edit_types:
                if ref == ref2 and alt == alt2:
                    edits[i] = 1
                    break
                if penalize_non_edit and ref == alt == ref2:
                    edits[i] = -1
                    break
    return(edits)

def get_edit_type(C2T_edits, G2A_edits, edit_per_read_thres=1, edit_majority_thres=0.6):
    # assign read label according to dominant edits
    total_edits = C2T_edits + G2A_edits
    edit_type = 'no_edits'
    if total_edits > edit_per_read_thres:
        if C2T_edits/total_edits > edit_majority_thres:
            edit_type = 'C2T_dominant'
        elif G2A_edits/total_edits > edit_majority_thres:
            edit_type = 'G2A_dominant'
        else:
            edit_type = 'mixed_edits'
    return edit_type

def read2covs(read, TF_center, flank_len, motif_strand, editable_pos_only=False, editable_bases = ['C', 'G']):
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len

    # for the flanking region, mark read positions as 1 and non-read positions 0
    covs = [0] * (flank_len*2+1)
    if editable_pos_only:
        aligned_pairs = read.get_aligned_pairs(with_seq=True, matches_only=True)
        for q_pos, r_pos, ref in aligned_pairs:
            ref = ref.upper()
            if motif_strand == '+':
                i = r_pos - flank_start
            else:
                i = flank_end - r_pos
            if (i >= 0) and (i <= flank_len*2) and (ref in editable_bases):
                covs[i] = 1
    else:
        if motif_strand == '+':
            i_start = read.reference_start - flank_start
            i_end = read.reference_end - flank_start
        else:
            i_start = flank_end - read.reference_end
            i_end = flank_end - read.reference_start
        for i in range(i_start, i_end):
            if (i >= 0) and (i <= flank_len*2):
                covs[i] = 1
    return(covs)

def covs_frac_in_range(covs, relative_pos_list, flank_len, verbose=False):
    idx_list = [i+flank_len for i in relative_pos_list]
    covs_in_range = [covs[i] for i in idx_list]
    if verbose:
        print(covs_in_range)
    if len(covs_in_range):
        return(np.mean(covs_in_range))
    else:
        return(float('nan'))

def prepare_df_reads_3readType(df_reads, row, flank_len = 150, 
                               center_trough_pos_list = [x for x in range(-10, 11)],
                               center_trough_covs_frac_thres = 0.5):
        chrom = row['chr']
        TF_center = row['center']
        strand = row['strand']
        df_reads['chr'] = chrom
        df_reads['center'] = TF_center
        df_reads['strand'] = strand

        # get edits list
        df_reads['C2T_edits'] = df_reads.apply(lambda row2: read2edits(row2['reads'], TF_center, flank_len, strand, edit_types=['C2T']), axis=1)
        df_reads['G2A_edits'] = df_reads.apply(lambda row2: read2edits(row2['reads'], TF_center, flank_len, strand, edit_types=['G2A']), axis=1)
        df_reads['read_edit_type'] = df_reads.apply(lambda row2: get_edit_type(sum(row2['C2T_edits']), sum(row2['G2A_edits'])), axis=1)
        df_reads['edits'] = df_reads.apply(lambda row2: row2['C2T_edits'] if row2['read_edit_type']=='C2T_dominant' else row2['G2A_edits'] if row2['read_edit_type']=='G2A_dominant' else [x + y for x, y in zip(row2['C2T_edits'], row2['G2A_edits'])], axis=1)
        
        # get coverage list
        df_reads['covs'] = df_reads.apply(lambda row2: read2covs(row2['reads'], row2['center'], flank_len, strand), axis=1)
        df_reads['editable_C_covs'] = df_reads.apply(lambda row2: read2covs(row2['reads'], row2['center'], flank_len, strand, editable_pos_only=True, editable_bases=['C']), axis=1)
        df_reads['editable_G_covs'] = df_reads.apply(lambda row2: read2covs(row2['reads'], row2['center'], flank_len, strand, editable_pos_only=True, editable_bases=['G']), axis=1)
        df_reads['editable_covs'] = df_reads.apply(lambda row2: row2['editable_C_covs'] if row2['read_edit_type']=='C2T_dominant' else row2['editable_G_covs'] if row2['read_edit_type']=='G2A_dominant' else [x + y for x, y in zip(row2['editable_C_covs'], row2['editable_G_covs'])], axis=1)

        # filter reads by coverage in feature regions
        df_reads['center_trough_covs_frac'] = df_reads['covs'].apply(lambda x: covs_frac_in_range(x, center_trough_pos_list, flank_len))
        df_reads = df_reads.loc[(df_reads['center_trough_covs_frac']>=center_trough_covs_frac_thres)]

        return(df_reads)

def motif_row_2_base_channel(fasta, row, flank_len=150):
    ref_seq = fasta.fetch(row['chr'], row['center']-flank_len, row['center']+flank_len+1)
    if row['strand'] == '-':
        ref_seq = Seq(ref_seq)
        ref_seq = ref_seq.reverse_complement()

    base_channel = [[0] * (flank_len*2+1) for _ in range(4)]
    oneHot_dict = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    for i in range(len(ref_seq)):
        ref = ref_seq[i]
        if ref in oneHot_dict.keys():
            base_channel[oneHot_dict[ref]][i] = 1
    return(base_channel)

def read_2_edit_channel(read, TF_center, flank_len, motif_strand, edit_types = ['C2T', 'G2A']):
    flank_start = TF_center - flank_len
    flank_end = TF_center + flank_len

    # for a given read, one-hot encode the 4 bases and the 2 edit types
    # output as a list of lists for the flanking region
    aligned_pairs = read.get_aligned_pairs(with_seq=True, matches_only=True)
    q_seq = read.query_sequence.upper()
    edit_channel = [[0] * (flank_len*2+1) for _ in range(2)]
    oneHot_dict = {'C2T': 0, 'G2A': 1}
    rc_dict = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

    for q_pos, r_pos, ref in aligned_pairs:
        ref = ref.upper()
        alt = q_seq[q_pos]

        if (ref in rc_dict.keys()) and (alt in rc_dict.keys()):
            if motif_strand == '+':
                i = r_pos - flank_start
            else:
                i = flank_end - r_pos
                ref = rc_dict[ref]
                alt = rc_dict[alt]

            if (i >= 0) and (i <= flank_len*2):
                edit_type = ref+'2'+alt
                if edit_type in edit_types:
                    edit_channel[oneHot_dict[edit_type]][i] = 1
    return(edit_channel)

def df_reads_2_oneHotMat(fasta, row, df_reads, flank_len=150, np_array=True):
    TF_center = row['center']
    strand = row['strand']
    oneHotMat = []

    # base channel
    base_channel = motif_row_2_base_channel(fasta, row, flank_len)
    
    # oneHotMat_all = base_channel + covs_channel + edit_channel
    df_reads['oneHotMat_all'] = df_reads.apply(lambda row2: base_channel + [row2['covs']] + read_2_edit_channel(row2['reads'], TF_center, flank_len, strand), axis=1)
    oneHotMat += df_reads['oneHotMat_all'].tolist()

    if np_array:
        return(np.array(oneHotMat))
    else:
        return(oneHotMat)

def motif_row_2_df_reads_2_oneHotMat(bam, fasta, row, 
                                     center_trough_pos_list, center_trough_covs_frac_thres = 0.5,
                                     flank_len=150):

    oneHotMat = None
    df_reads = motif_row_2_df_reads(bam, row)
    if len(df_reads):
        df_reads = prepare_df_reads_3readType(df_reads, row, flank_len, center_trough_pos_list, center_trough_covs_frac_thres)
        if len(df_reads):
            # calculate one hot matrix for each read type
            oneHotMat = df_reads_2_oneHotMat(fasta, row, df_reads, flank_len=flank_len)
    return(oneHotMat)

def expand_active_motif_features(df_motif_features):
    df_active_motif_features_expanded_all = pd.DataFrame()
    for index, row in df_motif_features.iterrows():
        center_pos_list = row['center_pos_list']
        l_peak_pos_list = row['l_peak_pos_list']
        r_peak_pos_list = row['r_peak_pos_list']
        center_mean_editFrac = row['footprint']
        l_peak_mean_editFrac = row['left_peak']
        r_peak_mean_editFrac = row['right_peak']

        df_active_motif_features_expanded = pd.DataFrame({'relative_pos': center_pos_list + l_peak_pos_list + r_peak_pos_list,
                                                 'feature': ['footprint'] * len(center_pos_list) + ['left_peak'] * len(l_peak_pos_list) + ['right_peak'] * len(r_peak_pos_list),
                                                 'mean_editFrac': [center_mean_editFrac] * len(center_pos_list) + [l_peak_mean_editFrac] * len(l_peak_pos_list) + [r_peak_mean_editFrac] * len(r_peak_pos_list)})
        df_active_motif_features_expanded_all = pd.concat([df_active_motif_features_expanded_all, df_active_motif_features_expanded], ignore_index=True)

    return df_active_motif_features_expanded_all

def edits_frac_in_range(edits, covs, relative_pos_list, flank_len, verbose=False):
    idx_list = [i+flank_len for i in relative_pos_list]
    edits_in_range = [edits[i] for i in idx_list if covs[i]]
    if verbose:
        print(edits_in_range)
    if len(edits_in_range):
        return(np.mean(edits_in_range))
    else:
        return(float('nan'))


def create_occuPIE_trainingSet_3states_chipseq(
    bam, fasta, df_motifs, 
    center_trough_pos_list, left_peak_pos_list, right_peak_pos_list, 
    trough_thres, peak_thres, global_thres,
    chipseq_col = 'mean_signalVal',
    flank_len=150, center_trough_covs_frac_thres = 0.5, 
    read_ct_thres = 1000000
):
    """
    Create training set for 3-state model with ChIP-seq signal.
    Returns:
        motif_base_oneHotMat (numpy.ndarray): one-hot encoded base channels for each motif, shape (n_motifs_with_reads, 4, 2*flank_len+1)
        read_emb_oneHotMat (numpy.ndarray): one-hot encoded read embeddings (coverage + edit channels), shape (n_reads, 3, 2*flank_len+1)
        read_label_oneHotMat (numpy.ndarray): one-hot encoded read labels, shape (n_reads, 3), columns [unbound, bound, recently bound]
        read_motif_ids (list of int): motif ID for each read, length n_reads
        chip_scores (list of float): ChIP-seq scores for each motif with reads, length n_motifs_with_reads
    """
    peak_pos_list = left_peak_pos_list + right_peak_pos_list

    # initialize read encoding one-hot matrix, read label one-hot matrix, read motif_ids, chip_scores, processed_read_ct_list, and motif_ct_with_reads
    read_emb_oneHotMat = [] # dimension: (n_reads, 3, 2*flank_len+1)
    read_label_oneHotMat = [] # dimension: (n_reads, 3)
    read_motif_ids = [] # dimension: (n_reads,)
    chip_scores = [] # dimension: (n_motifs_with_reads,)
    processed_read_ct_list = [0, 0, 0] # unbound, bound, recently bound read counts
    motif_ct_with_reads = 0
    motif_base_oneHotMat = []  # to collect per-motif base encodings

    for index, row in df_motifs.sample(frac=1).iterrows():
        TF_center = row['center']
        strand = row['strand']
        df_reads = motif_row_2_df_reads(bam, row)

        if len(df_reads):
            df_reads = prepare_df_reads_3readType(df_reads, row, flank_len, center_trough_pos_list, center_trough_covs_frac_thres)

            if len(df_reads):
                df_reads['trough_edits_frac'] = df_reads.apply(lambda row2: edits_frac_in_range(row2['edits'], row2['editable_covs'], center_trough_pos_list, flank_len), axis=1)
                df_reads['peak_edits_frac'] = df_reads.apply(lambda row2: edits_frac_in_range(row2['edits'], row2['editable_covs'], peak_pos_list, flank_len), axis=1)
                df_reads['global_edits_frac'] = df_reads.apply(lambda row2: edits_frac_in_range(row2['edits'], row2['editable_covs'], [x for x in range(-flank_len, flank_len+1)], flank_len), axis=1)
                df_reads = df_reads.dropna(subset=['trough_edits_frac', 'peak_edits_frac', 'global_edits_frac'])

                # label unbound bound, and recently bound reads
                df_unbound_reads = df_reads.loc[(df_reads['peak_edits_frac'] < peak_thres) & (df_reads['global_edits_frac'] < global_thres)].copy()
                df_bound_reads = df_reads.loc[(~df_reads.index.isin(df_unbound_reads.index)) & (df_reads['trough_edits_frac'] < trough_thres)].copy()
                df_recently_bound_reads = df_reads.loc[(~df_reads.index.isin(df_unbound_reads.index)) & (~df_reads.index.isin(df_bound_reads.index))].copy()

                if sum(processed_read_ct_list) <= read_ct_thres:
                    # record base encoding for this motif
                    base_channel = motif_row_2_base_channel(fasta, row, flank_len)
                    motif_base_oneHotMat.append(base_channel)

                    # append read coverage and edit channels for each read
                    for subset in (df_unbound_reads, df_bound_reads, df_recently_bound_reads):
                        for _, read_row in subset.iterrows():
                            read_emb_oneHotMat.append([read_row['covs']] + read_2_edit_channel(read_row['reads'], TF_center, flank_len, strand))

                    # append read label one-hot matrix
                    read_label_oneHotMat += [[1,0,0]] * len(df_unbound_reads) + [[0,1,0]] * len(df_bound_reads) + [[0,0,1]] * len(df_recently_bound_reads)

                    # add motif_id for each read and chip_score for each motif
                    motif_read_ct = len(df_unbound_reads) + len(df_bound_reads) + len(df_recently_bound_reads)
                    read_motif_ids += [motif_ct_with_reads] * motif_read_ct
                    chip_scores.append(row[chipseq_col])

                    motif_ct_with_reads += 1
                    processed_read_ct_list[0] += len(df_unbound_reads)
                    processed_read_ct_list[1] += len(df_bound_reads)
                    processed_read_ct_list[2] += len(df_recently_bound_reads)

                    if motif_ct_with_reads % 1000 == 0:
                        print(f"Processed motifs: {motif_ct_with_reads}, unbound reads: {processed_read_ct_list[0]}, bound reads: {processed_read_ct_list[1]}, recently bound reads: {processed_read_ct_list[2]}")
                        # print(f'motif_base_oneHotMat shape: {np.array(motif_base_oneHotMat).shape}')
                        # print(f'read_emb_oneHotMat shape: {np.array(read_emb_oneHotMat).shape}')
                        # print(f'read_label_oneHotMat shape: {np.array(read_label_oneHotMat).shape}')
                        # print(f'read_motif_ids shape: {np.array(read_motif_ids).shape}')
                        # print(f'chip_scores shape: {np.array(chip_scores).shape}')
                else:
                    print(f"Processed read count exceeds threshold: {read_ct_thres}")
                    break
    
    # finalize arrays
    motif_base_oneHotMat = np.asarray(motif_base_oneHotMat)
    read_emb_oneHotMat = np.asarray(read_emb_oneHotMat)
    read_label_oneHotMat = np.asarray(read_label_oneHotMat)
    read_motif_ids = np.array(read_motif_ids)
    chip_scores = np.array(chip_scores)
    return motif_base_oneHotMat, read_emb_oneHotMat, read_label_oneHotMat, read_motif_ids, chip_scores

def oneHotMat_2_edit_frac(read_emb_oneHotMat, read_motif_ids, motif_base_oneHotMat, edit_per_read_thres=1, edit_majority_thres=0.6):
    """
    Compute edit fraction across all reads in a vectorized manner.
    Args:
        read_emb_oneHotMat (np.ndarray): shape (n_reads, 3, 2*flank_len+1), read embeddings (coverage, C2T, G2A).
        read_motif_ids (list or np.ndarray): length n_reads, motif index per read.
        motif_base_oneHotMat (np.ndarray): shape (n_motifs, 4, 2*flank_len+1), base one-hot channels for each motif.
        edit_per_read_thres (int): minimum total edits to be considered edited.
        edit_majority_thres (float): fraction threshold to call dominant edit type.
    Returns:
        pd.DataFrame: columns 'relative_pos', 'edit_ct', 'total_ct', 'edit_frac'.
        Ideally edit_ct <= total_ct at each position. If edit_ct > total_ct, possible causes:
        (1) "other" reads with both C2T and G2A edits at the same position; (2) read/motif
        base mismatch (wrong read_motif_ids).
    """
    # shapes and dimensions
    n_reads, _, L = read_emb_oneHotMat.shape
    flank_len = (L - 1) // 2

    # extract channels
    covs = read_emb_oneHotMat[:, 0, :]        # (n_reads, L)
    C2T_ed = read_emb_oneHotMat[:, 1, :]
    G2A_ed = read_emb_oneHotMat[:, 2, :]

    # per-read edit sums
    C2T_sum = C2T_ed.sum(axis=1)
    G2A_sum = G2A_ed.sum(axis=1)
    total_edits = C2T_sum + G2A_sum

    # edit type masks
    mask_C2T = (total_edits > edit_per_read_thres) & (C2T_sum / total_edits > edit_majority_thres)
    mask_G2A = (total_edits > edit_per_read_thres) & (G2A_sum / total_edits > edit_majority_thres)
    mask_other = ~(mask_C2T | mask_G2A)

    # broadcast base channels per read
    motif_ids_arr = np.array(read_motif_ids)
    base_per_read = motif_base_oneHotMat[motif_ids_arr]  # (n_reads, 4, L)

    # coverage on C and G positions
    covs_C = (base_per_read[:, 3, :] * covs).astype(int)
    covs_G = (base_per_read[:, 2, :] * covs).astype(int)

    # Only count edits at positions where we also count coverage (edit <= cov at each (read, pos)).
    # Otherwise e.g. duplex mutations outside read [start,end] or ref-base mismatch give edit_ct > total_ct.
    sum_edits_C2T = (C2T_ed * covs_C)[mask_C2T].sum(axis=0)
    sum_covs_C2T = covs_C[mask_C2T].sum(axis=0)

    sum_edits_G2A = (G2A_ed * covs_G)[mask_G2A].sum(axis=0)
    sum_covs_G2A = covs_G[mask_G2A].sum(axis=0)

    # Other: at most one edit per (read, pos) where there is coverage
    edits_other = np.minimum((C2T_ed + G2A_ed), 1)
    covs_other = np.minimum(covs_C + covs_G, 1)
    sum_edits_other = (edits_other * covs_other)[mask_other].sum(axis=0)
    sum_covs_other = (covs_other)[mask_other].sum(axis=0)

    # total accumulation
    edits = sum_edits_C2T + sum_edits_G2A + sum_edits_other
    covs_total = sum_covs_C2T + sum_covs_G2A + sum_covs_other

    # calculate fraction
    edit_frac = edits / covs_total

    df_edit_frac = pd.DataFrame({
        'relative_pos': np.arange(-flank_len, flank_len+1),
        'edit_ct': edits,
        'total_ct': covs_total,
        'edit_frac': edit_frac
    })
    return df_edit_frac

def oneHotMat_2_edit_frac_by_read_type_3states(read_emb_oneHotMat, read_label_oneHotMat, read_motif_ids, motif_base_oneHotMat):
    """
    Calculate edit fraction for each read type
    input:
    1. read_emb_oneHotMat, dimension: (n_reads, 7, 2*flank_len+1), flank_len is inferred from the shape of read_emb_oneHotMat
    2. read_label_oneHotMat, dimension: (n_reads, 3), columns: unbound, bound, recently bound
    output:
    1. df_composite_edit_frac, dimension: (n_reads, 2*flank_len+1), columns: relative_pos, edit_frac, read_type
    """
    df_composite_edit_frac = pd.DataFrame()
    for i in range(3):
        mask = read_label_oneHotMat[:, i] == 1
        read_emb_oneHotMat_label = read_emb_oneHotMat[mask,:,:]
        read_motif_ids_label = read_motif_ids[mask]
        df_temp = oneHotMat_2_edit_frac(read_emb_oneHotMat_label, read_motif_ids_label, motif_base_oneHotMat)
        df_temp['read_type'] = ['unbound', 'bound', 'recently bound'][i]
        df_composite_edit_frac = pd.concat([df_composite_edit_frac, df_temp])
    return(df_composite_edit_frac)
