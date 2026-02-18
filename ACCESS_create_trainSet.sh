#!/bin/bash -l

PROJ_PATH=/net/bgm/sherwood/NGS_analysis_proj
SCRIPT_PATH=$PROJ_PATH/script
SCRIPT_PATH_2=/net/home/tianyu/Tian_script
SCRIPT_PATH_3=/net/bgm/sherwood/UltimaGen_scripts
qsub_options="-N create_trainingSet_3stateModel -b y -j y -q all.q@compute-0-0,all.q@compute-0-1,all.q@compute-0-2 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out -pe serial 16"


python ./ACCESS_v2/scripts/access3_create_trainSet_3States.py \
	./UltimaGen_datasets/bulkATACseq/bowtie2_out/bam/merged/all/best_quality/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam \
	./NGS_analysis_proj/data/ATACseq_041023/genome/hg38_core.fa \
	./factorbook_data/UltimaGen/motif_features_v3 \
	HepG2 \
	CTCF \
	ENCSR000BIE_VBRSYGCCMYCTGSTGGC \
	./UltimaGen_datasets/bulkATACseq/trainingSet_3stateModel_v3 \
	--predefined_labels_outDir ./factorbook_data/UltimaGen/predefined_labels_v3

python ./ACCESS_v2/scripts/access3_create_trainSet_3States.py \
	./UltimaGen_datasets/bulkATACseq/bowtie2_out/bam/merged/all/best_quality/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam \
	./NGS_analysis_proj/data/ATACseq_041023/genome/hg38_core.fa \
	./factorbook_data/UltimaGen/motif_features_v3 \
	HepG2 \
	NRF1 \
	ENCSR853ADA_CWSTGCGCATGCGCV \
	./UltimaGen_datasets/bulkATACseq/trainingSet_3stateModel_v3 \
	--predefined_labels_outDir ./factorbook_data/UltimaGen/predefined_labels_v3





# DATA_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/Sitara_ACCESS_starvation_022825
# BAM_PATH=$DATA_PATH/bowtie2_out/bam/merged
# GENOME_PATH=/net/bgm/sherwood/NGS_analysis_proj/data/ATACseq_041023/genome
# FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
# BED_PATH=$FACTORBOOK_PATH/UltimaGen
# MOTIF_FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v2

# H5_PATH=$DATA_PATH/trainingSet_3stateModel_v2
# PREDEFINED_LABEL_PATH=$DATA_PATH/predefined_labels_v2

# ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"


# TF_summary=$FACTORBOOK_PATH/UltimaGen/stats/TF_summary.features_filtered.csv
# mkdir -p $H5_PATH
# mkdir -p $PREDEFINED_LABEL_PATH

# [ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
# tail -n +2 "$TF_summary" | while IFS=',' read -r cell_type TF_name motif_str rest
# do
#     if [ "$cell_type" == "HepG2" ]; then
#         # plt_fname="$PREDEFINED_LABEL_PATH/plots/${cell_type}_${TF_name}_${motif_str}.predefined_labels.pdf"
#         # if [ ! -f "$plt_fname" ]; then
#         #     echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#     	#     qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v3.py $BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
#         # fi

#         echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
#     	qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v2.py $BAM_PATH/Sitara_HepG2_ACCESS-ATAC__250_nM_DddSs_-only_1.hg38_core.merged.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
#     fi
# done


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


















