# OccuPIE

**Occupancy Prediction and Imputation Engine** for transcription factor binding using ACCESS-ATAC-seq and ACCESS-Duplex-seq data.

OccuPIE is a CNN-based pipeline that predicts transcription factor (TF) occupancy states at single-read resolution from chromatin accessibility sequencing data. It classifies individual reads into three states — **unbound**, **bound**, and **recently bound** — using cytosine deaminase–generated edit patterns as features, then aggregates predictions to estimate motif-level occupancy. The pipeline also supports allele-specific occupancy prediction using phased variant information from both ACCESS-ATAC-seq and Duplex-seq data.

## Pipeline Overview

```mermaid
graph TD
    A[ENCODE Factorbook Motifs] --> B[Motif Preprocessing]
    B --> B1[Filter motif summary]
    B1 --> B2[Download ChIP-seq bigWig]
    B2 --> B3[Annotate motifs with ChIP-seq signal]
    B3 --> B4[Generate summary statistics]

    B4 --> C[Create Training Set]
    C -->|BAM + FASTA + Motif Features| D[HDF5 Training Data]

    D --> E[Train 3-State CNN Model]
    E -->|Cross-entropy + Ranking Loss| F[Trained Model]

    F --> G{Prediction Mode}
    G -->|Standard| H[Predict Occupancy]
    G -->|Allele-specific| I[Allelic Occupancy<br/>ACCESS-ATAC-seq]
    G -->|Allele-specific| J[Allelic Occupancy<br/>Duplex-seq]

    H --> K[Read Type Fractions per Motif]
    I --> K
    J --> K

    B4 --> L[Find Adjacent Motifs]
    L --> M[Co-binding TF Pairs]

    style A fill:#e1f5fe
    style F fill:#c8e6c9
    style K fill:#fff9c4
    style M fill:#fff9c4
```

## Repository Structure

```
OccuPIE/
├── scripts/
│   ├── access_util.py                                        # Core utility functions
│   ├── access_v2_util.py                                     # V2 utilities (read extraction, one-hot encoding, training data generation)
│   ├── access11_filter_motif_summary.py                      # Filter Factorbook motifs by e-value/occurrence
│   ├── access12_download_bigwig.py                           # Download ChIP-seq signal files from ENCODE
│   ├── access13_annotate_motif_beds.py                       # Annotate motifs with ChIP-seq signal (Active/Inactive)
│   ├── access14_summarize_motif_beds.py                      # Generate motif annotation statistics
│   ├── access3_create_trainSet_3States.py                    # Create training/test datasets with 3-state labels
│   ├── access3_fitModel_3States.py                           # Train CNN occupancy model
│   ├── access3_fitModel_3States_test.py                      # Train model (alternative configuration)
│   ├── access71_predict_occupancy_3stateModel.py             # Predict occupancy for active motifs
│   ├── access71_predict_occupancy_3stateModel_allelic_ver.py # Allele-specific prediction (ACCESS-ATAC-seq)
│   ├── duplexSeq_predict_occupancy_3stateModel_allelic_ver.py# Allele-specific prediction (Duplex-seq)
│   ├── find_adjacent_motifs.py                               # Identify co-binding TF motif pairs
│   └── motif_chipseq_score.py                                # Annotate motifs with ChIP-seq scores
├── ACCESS_factorbook_motif_preprocess.sh   # Motif preprocessing workflow
├── ACCESS_create_trainSet.sh               # Training set creation
├── ACCESS_trainModel.sh                    # Model training
├── ACCESS_predict_occupancy_3stateModel.sh # Standard occupancy prediction
├── ACCESS_predict_occupancy_3stateModel_allelic_ver.sh  # Allelic occupancy prediction
├── ACCESS_find_adjacent_motifs.sh          # Co-binding motif analysis
└── README.md
```

## Dependencies

OccuPIE requires Python 3 and the following packages:

- **Deep learning:** tensorflow, keras, scikit-learn
- **Genomics:** pysam, pyBigWig, pyranges, biopython
- **Data handling:** pandas, numpy, h5py, scipy
- **Visualization:** plotnine
- **Other:** requests, tqdm

A conda environment is recommended:

```bash
conda create -n access python=3.10
conda activate access
pip install tensorflow pysam pyBigWig pyranges biopython pandas numpy h5py scipy plotnine scikit-learn requests tqdm
```

Additionally, a reference genome (hg38) indexed FASTA is required.

## Usage

### 1. Motif Preprocessing

Filter ENCODE Factorbook motifs, download ChIP-seq signal, and annotate motif sites:

```bash
# Filter motif summary by e-value and occurrence
python scripts/access11_filter_motif_summary.py <motif_summary_csv> <output_csv>

# Download ChIP-seq bigWig files from ENCODE
python scripts/access12_download_bigwig.py <filtered_summary_csv> <output_dir>

# Annotate motifs as Active/Inactive using ChIP-seq peaks
python scripts/access13_annotate_motif_beds.py <fimo_tsv> <narrowPeak_bed> <bigwig> <output_csv>

# Summarize annotation statistics
python scripts/access14_summarize_motif_beds.py <motif_summary_csv> <motif_dir> <output_csv>
```

### 2. Create Training Data

Generate HDF5 training datasets with 3-state labels (Unbound, Bound, Recently Bound) from ACCESS-ATAC-seq BAM files:

```bash
python scripts/access3_create_trainSet_3States.py \
    <bam_file> \
    <genome_fasta> \
    <motif_features_dir> \
    <cell_type> \
    <TF_name> \
    <motif_string> \
    <output_dir> \
    --predefined_labels_outDir <labels_dir>
```

### 3. Train Model

Train a CNN model with combined read-level cross-entropy and motif-level ranking loss:

```bash
python scripts/access3_fitModel_3States.py \
    <training_h5> \
    --corr pearson \
    --lambda_read 1 \
    --lambda_rank 1 \
    --margin 0 \
    --out_model <output_model.keras> \
    --plot_out <training_plot.pdf>
```

### 4. Predict Occupancy

**Standard prediction** from ACCESS-ATAC-seq reads:

```bash
python scripts/access71_predict_occupancy_3stateModel.py \
    <bam_file> \
    <genome_fasta> \
    <motif_sites_csv> \
    <motif_features_csv> \
    <trained_model.pkl> \
    <output.csv.gz> \
    --read_ct_thres 1
```

**Allele-specific prediction** from ACCESS-ATAC-seq reads:

```bash
python scripts/access71_predict_occupancy_3stateModel_allelic_ver.py \
    <bam_file> \
    <genome_fasta> \
    <allele_csv> \
    <motif_features_csv> \
    <trained_model.pkl> \
    <output.csv.gz> \
    --read_ct_thres 1
```

**Allele-specific prediction** from Duplex-seq reads:

```bash
python scripts/duplexSeq_predict_occupancy_3stateModel_allelic_ver.py \
    <duplex_read_dir> \
    <genome_fasta> \
    <allele_csv> \
    <motif_features_csv> \
    <trained_model.pkl> \
    <output.csv.gz> \
    --read_ct_thres 1 \
    --edit_frac_out <edit_frac.csv.gz>
```

### 5. Co-binding Analysis

Identify adjacent TF motif pairs within a distance threshold:

```bash
python scripts/find_adjacent_motifs.py \
    <motif_dir> \
    <cell_type> \
    <TF_name> \
    <output.csv.gz> \
    --min_dist 1 \
    --max_dist 100
```

## Citation

If you use OccuPIE, please cite:

> Yu T, Li Z, Gibbs E, Iwase R, Francoeur MJ, Phan Qv, Zhao J, Rosin J, Cole PA, Pinello L, Sherwood RI. **Deaminase-mediated chromatin accessibility profiling with single-allele resolution.** *bioRxiv* (2024). doi: [10.1101/2024.12.17.628768](https://doi.org/10.1101/2024.12.17.628768)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
