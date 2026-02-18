#!/usr/bin/env python3
import os
import argparse
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def main():
    parser = argparse.ArgumentParser(description="Filter Factorbook motif summary by e-value and occurrence.")
    parser.add_argument('motif_summary_in', type=str, help='Input motif sumamry file.')
    parser.add_argument('motif_summary_out', type=str, help='Output filtered motif sumamry file.')
    parser.add_argument('--motif_list_in', 
                        type=str, 
                        default=None, 
                        help=('A list of TF motif name (one per line) to include in the filtering process. \n'
                              'Default: None'))

    args = parser.parse_args()
    motif_summary_in = args.motif_summary_in
    motif_summary_out = args.motif_summary_out
    motif_list_in = args.motif_list_in
    
    # Read data
    # Check if input file has index column
    with open(motif_summary_in) as f:
        header = f.readline().strip().split(',')
    if header[0] == '' or header[0].lower() in ['unnamed: 0', 'index']:
        df = pd.read_csv(motif_summary_in, index_col=0)
    else:
        df = pd.read_csv(motif_summary_in)

    df = df.rename(columns={'Target': 'TF', 'Biosample': 'cell_type', 'Identifier': 'experiment_id'})

    # filter by master TF list
    if motif_list_in is not None:
        df_TF_master = pd.read_csv(motif_list_in)
        df = df[df['TF'].isin(df_TF_master['TF'])].reset_index(drop=True)

    # Clean and format data
    df['e_value'] = df['e_value'].replace('< 1e-300', '0').astype(float)
    df['occurence'] = df['occurence'].apply(lambda x: x.replace(',', '').split(' / ')[0]).astype("int64")

    # Filter by minimum e-value and maximum occurrence
    min_e_values = df.groupby(['TF', 'cell_type'])['e_value'].transform('min')
    df = df[df['e_value'] == min_e_values].reset_index(drop=True)

    max_occurrences = df.groupby(['TF', 'cell_type'])['occurence'].transform('max')
    df = df[df['occurence'] == max_occurrences].reset_index(drop=True)

    # Save filtered summary
    selected_cols = ['TF', 'cell_type', 'experiment_id', 'e_value', 'occurence', 'consensus_seq']

    df[selected_cols].to_csv(motif_summary_out, index=False)
    logging.info(f"Filtered motif summary saved to {motif_summary_out}")

if __name__ == '__main__':
    main()
