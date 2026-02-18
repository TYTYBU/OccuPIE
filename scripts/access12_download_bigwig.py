#!/usr/bin/env python3
import os
import argparse
import logging
import pandas as pd
import requests
import subprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Download bigWig files from Factorbook data based on filtered summary.")
    parser.add_argument('motif_summary_in', type=str, help='Input motif sumamry file.')
    parser.add_argument('bigwigDir', type=str, help="Directory to store downloaded bigWig files.")

    args = parser.parse_args()

    motif_summary_in = args.motif_summary_in
    bigwig_dir = args.bigwigDir
    os.makedirs(bigwig_dir, exist_ok=True)

    base_url = "https://www.encodeproject.org"
    df = pd.read_csv(motif_summary_in)

    for _, row in df.iterrows():
        tf, cell_type, identifier = row['TF'], row['cell_type'], row['experiment_id']

        experiment_url = f"{base_url}/experiments/{identifier}/?format=json"
        logging.info(f"Fetching metadata for {tf} in {cell_type}, identifier: {identifier}")

        try:
            response = requests.get(experiment_url, headers={"Accept": "application/json"})
            response.raise_for_status()
        except requests.RequestException as e:
            logging.error(f"Request failed for {identifier}: {e}")
            continue

        data = response.json()
        df_files = pd.json_normalize(data.get("files", []))
        if df_files.empty:
            logging.warning(f"No files found for {tf} ({cell_type}, {identifier})")
            continue

        # Filter for bigWig files with specific criteria
        df_bigwig = df_files.loc[
            (df_files["file_format"] == "bigWig") &
            (df_files['preferred_default']) &
            (df_files['status'] == 'released') &
            (df_files['assembly'] == 'GRCh38') &
            (df_files['output_type'] == 'signal p-value')
        ]
        if df_bigwig.empty:
            logging.warning(f"No suitable bigWig file found for {tf} ({cell_type}, {identifier})")
            continue

        file_url = f"{base_url}{df_bigwig['href'].values[0]}"
        file_name = f"{cell_type}_{tf}_{identifier}.bigWig"
        file_path = os.path.join(bigwig_dir, file_name)

        logging.info(f"Downloading {file_name} from {file_url}")
        try:
            subprocess.run(['wget', '-O', file_path, file_url], check=True)
            logging.info(f"Downloaded {file_name}")
        except subprocess.CalledProcessError as e:
            logging.error(f"Failed to download {file_name}: {e}")


if __name__ == '__main__':
    main()
