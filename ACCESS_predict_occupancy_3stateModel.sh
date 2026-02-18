#!/bin/bash -l

PROJ_PATH=/net/bgm/sherwood/NGS_analysis_proj
SCRIPT_PATH=/net/bgm/sherwood/ACCESS_v2/scripts/
SCRIPT_PATH_2=/net/home/tianyu/Tian_script
SCRIPT_PATH_3=/net/bgm/sherwood/UltimaGen_scripts
qsub_options="-N predict_occupancy -b y -j y -q all.q@compute-0-0,all.q@compute-0-1 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out -pe serial 4"


DATA_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/Sitara_ACCESS_Ddd-BHLHE40_fusion_061625
BAM_PATH=$DATA_PATH/bwameth_bam
# DATA_PATH=/net/bgm/sherwood/UltimaGen_datasets/bulkATACseq
# BAM_PATH=$DATA_PATH/bowtie2_out/bam/merged/all/best_quality

GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome
FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
MOTIF_PATH=$FACTORBOOK_PATH/motif_annotated
FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v2

OCCU_PATH=$DATA_PATH/occupancy_out
# OCCU_PATH=$DATA_PATH/occupancy_central/bwameth
# OCCU_PATH=$DATA_PATH/occupancy_central/bowtie2_iterative

ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"


# TF_summary=$FACTORBOOK_PATH/TF_summary/TF_summary_access1_final.csv
# mkdir -p $OCCU_PATH

# [ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
# tail -n +2 "$TF_summary" | while IFS=',' read -r TF_name cell_type experiment_id e_value occurence motif_str rest
# do
#     if [ "$cell_type" == "HepG2" ]; then
#         echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#         for f in $BAM_PATH/*HepG2*.hg38_core.bam
#         do
#             f2=$(basename $f .hg38_core.bam)
#             # qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel.py $f $GENOME_PATH/hg38_core.fa $MOTIF_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motifs.csv.gz $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"

#             out_fname="$OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz"
#             if [ ! -f "$out_fname" ]; then
#                 qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel.py $f $GENOME_PATH/hg38_core.fa $MOTIF_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motifs.csv.gz $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"
#             fi
#         done
#     fi
# done




# specific TFs
cell_type="HepG2"
TF_name="BHLHE40"
experiment_id="ENCSR000EDT"
motif_str="GCACGTGACB"
mkdir -p $OCCU_PATH

echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
for f in $BAM_PATH/*.hg38_core.bam
do
    f2=$(basename $f .hg38_core.bam)
    qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access71_predict_occupancy_3stateModel.py $f $GENOME_PATH/hg38_core.fa $MOTIF_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motifs.csv.gz $FEATURE_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motif_features.csv $MODEL_PATH/${cell_type}_${TF_name}_${experiment_id}_${motif_str}__3stateModels.pkl $OCCU_PATH/${f2}.${TF_name}.read_type_frac.csv.gz --read_ct_thres 1"
done







# DATA_PATH=/net/bgm/sherwood/UltimaGen_datasets/bulkATACseq
# BAM_PATH=$DATA_PATH/bowtie2_out/bam/merged/all/best_quality
# GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome
# FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
# BED_PATH=$FACTORBOOK_PATH/UltimaGen
# H5_PATH=$DATA_PATH/trainingSet_3stateModel_v2
# MOTIF_FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2
# PREDEFINED_LABEL_PATH=$FACTORBOOK_PATH/UltimaGen/predefined_labels_v2
# ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"


# TF_summary=$FACTORBOOK_PATH/UltimaGen/stats/TF_summary.features_filtered.csv
# # TF_summary=$FACTORBOOK_PATH/UltimaGen/stats/TF_summary.features_all.csv
# mkdir -p $H5_PATH
# mkdir -p $MOTIF_FEATURE_PATH
# mkdir -p $PREDEFINED_LABEL_PATH

# [ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
# tail -n +2 "$TF_summary" | while IFS=',' read -r cell_type TF_name motif_str rest
# do
#     if [ "$cell_type" == "K562" ]; then
#         echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#         qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v2.py $BAM_PATH/062424_K562_concurrent_ACCESS-ATAC.dedup.hg38_core.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
#     fi

#     if [ "$cell_type" == "HepG2" ]; then
#         # plt_fname="$PREDEFINED_LABEL_PATH/plots/${cell_type}_${TF_name}_${motif_str}.predefined_labels.pdf"
#         # if [ ! -f "$plt_fname" ]; then
#         #     echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#     	#     qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v3.py $BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
#         # fi

#         echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#     	qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v2.py $BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
#     fi
# done


















