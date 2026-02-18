#!/bin/bash -l

# script paths and environment setting
SCRIPT_PATH=/net/bgm/sherwood/ACCESS_v2/scripts/
SCRIPT_PATH_2=/net/home/tianyu/Tian_script
SCRIPT_PATH_3=/net/bgm/sherwood/UltimaGen_scripts
qsub_options="-N predict_occupancy -b y -j y -q all.q@compute-0-0,all.q@compute-0-1 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out -pe serial 4"
ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"


# # using ACCESS-ATAC-seq reads

# # project directory and output directory
# PROJ_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/ACCESS_central/HepG2_phased/
# ALLELE_PATH=$PROJ_DIR/HepG2_alleles_ACCESS-ATAC
# OCCU_PATH=$PROJ_DIR/HepG2_allelic_occupancy_ACCESS-ATAC
# mkdir -p $OCCU_PATH

# # alignment data directory and genome path
# DATA_PATH=/net/bgm/sherwood/UltimaGen_datasets/bulkATACseq
# BAM_PATH=$DATA_PATH/bowtie2_out/bam/merged/all/best_quality
# GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome

# f=$BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam
# f2=$(basename $f .hg38_core.bam)

# # motif data and model paths
# FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
# FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
# MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v2

# # calculate occupancy for all TFs (using ACCESS-ATAC-seq reads)
# TF_summary=$FACTORBOOK_PATH/TF_summary/TF_summary_access1_final.csv # TF summary file
# [ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
# tail -n +2 "$TF_summary" | while IFS=',' read -r TF_name cell_type experiment_id e_value occurence motif_str rest
# do
#     if [ "$cell_type" == "HepG2" ]; then
#         echo "cell type: $cell_type, TF name: $TF_name, experiment id: $experiment_id, motif string: $motif_str"
#         if [ ! -f "$ALLELE_PATH/${TF_name}.csv" ]; then
#             echo "allele file $ALLELE_PATH/${TF_name}.csv not found for $TF_name; skipping."
#             continue
#         fi
#         qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"
#     fi
# done



# using Duplex-Seq reads

# project directory and output directory
PROJ_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/ACCESS_central/HepG2_phased/
ALLELE_PATH=$PROJ_DIR/HepG2_alleles_DuplexSeq
OCCU_PATH=$PROJ_DIR/HepG2_allelic_occupancy_DuplexSeq
mkdir -p $OCCU_PATH

# duplex read directory and genome path
DUPLEX_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/UltimaGen_ACCESS_DuplexSeq_073025/duplex_out_all_TFs
DUPLEX_LABEL="0525_HepG2_DupACCESS"
GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome

# motif data and model paths
FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v2

# calculate occupancy for all TFs (using Duplex-Seq reads)
TF_summary=$FACTORBOOK_PATH/TF_summary/TF_summary_access1_final.csv # TF summary file
[ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
tail -n +2 "$TF_summary" | while IFS=',' read -r TF_name cell_type experiment_id e_value occurence motif_str rest
do
    if [ "$cell_type" == "HepG2" ]; then
        echo "cell type: $cell_type, TF name: $TF_name, experiment id: $experiment_id, motif string: $motif_str"
        if [ ! -f "$ALLELE_PATH/${TF_name}.csv" ]; then
            echo "allele file $ALLELE_PATH/${TF_name}.csv not found for $TF_name; skipping."
            continue
        fi
        
        # qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/duplexSeq_predict_occupancy_3stateModel_allelic_ver.py $DUPLEX_DIR $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${DUPLEX_LABEL}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"
        
        mkdir -p $OCCU_PATH/edit_frac
        qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/duplexSeq_predict_occupancy_3stateModel_allelic_ver.py $DUPLEX_DIR $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${DUPLEX_LABEL}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1 --edit_frac_out $OCCU_PATH/edit_frac/${DUPLEX_LABEL}.${TF_name}.edit_frac.csv.gz"
    fi
done



# # calculate occupancy for specific TFs (using Duplex-Seq reads)
# PROJ_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/ACCESS_central/HepG2_phased/
# ALLELE_PATH=$PROJ_DIR/HepG2_alleles_DuplexSeq
# DUPLEX_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/UltimaGen_ACCESS_DuplexSeq_073025/duplex_out_all_TFs
# DUPLEX_LABEL="0525_HepG2_DupACCESS"
# OCCU_PATH_DUPLEX=$PROJ_DIR/HepG2_allelic_occupancy_DuplexSeq
# mkdir -p $OCCU_PATH_DUPLEX

# # motif data, model, and genome paths
# FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
# FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
# MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v2
# GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome

# cell_type="HepG2"
# TF_name="TEAD1"
# experiment_id="ENCSR497JLX"
# motif_str="SBCWGGAATGY"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# # qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/duplexSeq_predict_occupancy_3stateModel_allelic_ver.py $DUPLEX_DIR $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH_DUPLEX/${DUPLEX_LABEL}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/duplexSeq_predict_occupancy_3stateModel_allelic_ver.py $DUPLEX_DIR $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH_DUPLEX/${DUPLEX_LABEL}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1 --edit_frac_out $OCCU_PATH_DUPLEX/edit_frac/${DUPLEX_LABEL}.${TF_name}.edit_frac.csv.gz"










# # specific TFs
# DATA_PATH=/net/bgm/sherwood/UltimaGen_datasets/bulkATACseq
# BAM_PATH=$DATA_PATH/bowtie2_out/bam/merged/all/best_quality

# GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome
# FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
# MOTIF_PATH=$FACTORBOOK_PATH/motif_annotated
# FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
# MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v2

# PROJ_DIR=/net/bgm/sherwood/NGS_analysis_proj/data/ACCESS_central/HepG2_phased/
# ALLELE_PATH=$PROJ_DIR/HepG2_alleles_ACCESS-ATAC
# OCCU_PATH=$PROJ_DIR/HepG2_allelic_occupancy_ACCESS-ATAC
# mkdir -p $OCCU_PATH



# f=$BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam
# f2=$(basename $f .hg38_core.bam)

# cell_type="HepG2"
# TF_name="CTCF"
# experiment_id="ENCSR000BIE"
# motif_str="VBRSYGCCMYCTGSTGGC"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"

# cell_type="HepG2"
# TF_name="NRF1"
# experiment_id="ENCSR853ADA"
# motif_str="CWSTGCGCATGCGCV"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"

# cell_type="HepG2"
# TF_name="USF1"
# experiment_id="ENCSR000BGM"
# motif_str="GTCACGTGRCS"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"

# cell_type="HepG2"
# TF_name="CEBPA"
# experiment_id="ENCSR142IGM"
# motif_str="NNKRTTGCACAAYHN"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"

# cell_type="HepG2"
# TF_name="GABPA"
# experiment_id="ENCSR269TNX"
# motif_str="VVNKBCACTTCCGGY"
# echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel_allelic_ver.py $f $GENOME_PATH/hg38_core.fa $ALLELE_PATH/${TF_name}.csv $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"






















