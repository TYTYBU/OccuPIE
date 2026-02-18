import os
import argparse
import pandas as pd
import numpy as np
import gzip
import logging

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

def parse_args():
    parser = argparse.ArgumentParser(
        description='This script summarizes and filters motifs based on various stats. For TFs with multiple motif bed files, the representative motif is selected by e-value and then by active (bound) motif count.',
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('motif_summary_in', type=str, help='Input motif summary file.')
    parser.add_argument('motif_dir', type=str, help='Motif site files directory.')
    parser.add_argument('motif_summary_out', type=str, help='Output motif summary file.')
    parser.add_argument('--plot_dir', type=str, default=None, help='Directory to save plots. Default: None')

    return parser.parse_args()

# load arguments
args = parse_args()
motif_summary_in = args.motif_summary_in
motif_dir = args.motif_dir
motif_summary_out = args.motif_summary_out
plot_dir = args.plot_dir

# read summary
df = pd.read_csv(motif_summary_in)
df['n_active'] = np.nan
df['n_inactive'] = np.nan
df['active_signalVal_corr'] = np.nan

# create plot directory if needed
if plot_dir:
    os.makedirs(plot_dir, exist_ok=True)

logging.info(f'Reading TF motif site files from {motif_dir}')
for index, row in df.iterrows():
    cell_type, TF_name, experiment_id, motif_str = row['cell_type'], row['TF'], row['experiment_id'], row['consensus_seq']
    motif_in = f'{motif_dir}/{cell_type}_{TF_name}_{experiment_id}_{motif_str}.motifs.csv.gz'

    if os.path.exists(motif_in):
        df_motifs = pd.read_csv(motif_in)

        # count active and inactive motifs
        n_active = df_motifs.loc[df_motifs['motif_type'] == 'Active'].shape[0]
        n_inactive = df_motifs.loc[df_motifs['motif_type'] == 'Inactive'].shape[0]
        df.at[index, 'n_active'] = n_active
        df.at[index, 'n_inactive'] = n_inactive

        # correlation between narrowPeak_signalVal and mean_signalVal for active motifs
        df_active = df_motifs.loc[df_motifs['motif_type'] == 'Active'].copy()
        if not df_active.empty:
            df_active = df_active[
                (df_active['mean_signalVal'].between(df_active['mean_signalVal'].quantile(0.05), df_active['mean_signalVal'].quantile(0.95))) &
                (df_active['narrowPeak_signalVal'].between(df_active['narrowPeak_signalVal'].quantile(0.05), df_active['narrowPeak_signalVal'].quantile(0.95)))
            ]
            corr = df_active[['narrowPeak_signalVal', 'mean_signalVal']].corr(method='pearson').iloc[0,1]
            df.at[index, 'active_signalVal_corr'] = corr

        # plot distribution of mean_signalVal
        if plot_dir:
            # Scatter plot with density plots along axes
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(6, 6))
            grid = plt.GridSpec(4, 4, hspace=0.5, wspace=0.5)

            main_ax = fig.add_subplot(grid[1:4, 0:3])
            y_hist = fig.add_subplot(grid[1:4, 3], sharey=main_ax)
            x_hist = fig.add_subplot(grid[0, 0:3], sharex=main_ax)

            main_ax.scatter(df_active['mean_signalVal'], df_active['narrowPeak_signalVal'], color='blue', alpha=0.5, s=10)
            main_ax.set_title(f'{TF_name} ({cell_type})')
            main_ax.set_xlabel('mean_signalVal')
            main_ax.set_ylabel('narrowPeak_signalVal')

            x_hist.hist(df_active['mean_signalVal'], bins=50, color='blue', alpha=0.6)
            y_hist.hist(df_active['narrowPeak_signalVal'], bins=50, orientation='horizontal', color='blue', alpha=0.6)

            x_hist.axis('off')
            y_hist.axis('off')

            plot_file = os.path.join(plot_dir, f'{cell_type}_{TF_name}_{experiment_id}_{motif_str}.pdf')
            fig.savefig(plot_file)
            plt.close(fig)
            logging.info(f"Saved plot: {plot_file}")
    else:
        logging.warning(f'Motif file {motif_in} does not exist.')

# save updated summary
df.to_csv(motif_summary_out, index=False)
logging.info(f"Updated motif summary saved to {motif_summary_out}")
