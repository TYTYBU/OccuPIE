#!/bin/bash -l

PROJ_PATH=/net/bgm/sherwood/NGS_analysis_proj
SCRIPT_PATH=/net/bgm/sherwood/ACCESS_v2/scripts/
SCRIPT_PATH_2=/net/home/tianyu/Tian_script
SCRIPT_PATH_3=/net/bgm/sherwood/UltimaGen_scripts
qsub_options="-N factorbook_preprocess -b y -j y -q all.q@compute-0-0,all.q@compute-0-1 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out"



FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"


# # step 1: filter motif summary by evalue and occurance and master TF list
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access11_filter_motif_summary.py $FACTORBOOK_PATH/factorbook_MEME_motif_summary_with_chipseq_peaks.csv $FACTORBOOK_PATH/factorbook_MEME_motif_summary_with_chipseq_peaks_filtered_by_evalue_occurence.csv --motif_list_in $FACTORBOOK_PATH/TF_master_list.csv"

# # step 2: download bigwig files
# mkdir -p $FACTORBOOK_PATH/chipseq_bigwig
# qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access12_download_bigwig.py $FACTORBOOK_PATH/factorbook_MEME_motif_summary_with_chipseq_peaks_filtered_by_evalue_occurence.csv $FACTORBOOK_PATH/chipseq_bigwig"

# # step 3: annotate motif sites with chipseq scores
# TF_summary=$FACTORBOOK_PATH/factorbook_MEME_motif_summary_with_chipseq_peaks_filtered_by_evalue_occurence.csv
# mkdir -p $FACTORBOOK_PATH/motif_annotated

# [ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
# tail -n +2 "$TF_summary" | while IFS=',' read -r TF_name cell_type experiment_id e_value occurence motif_str
# do
# 	echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
# 	fimo_path=$FACTORBOOK_PATH/motif_matching/${cell_type}/${TF_name}_${experiment_id}_${motif_str}/fimo.tsv
# 	narrowPeak_path=$FACTORBOOK_PATH/chipseq_peaks/${cell_type}/${TF_name}_${experiment_id}.bed.gz
# 	bigwig_path=$FACTORBOOK_PATH/chipseq_bigwig/${cell_type}_${TF_name}_${experiment_id}.bigWig
#     qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access13_annotate_motif_beds.py $fimo_path $narrowPeak_path $bigwig_path $FACTORBOOK_PATH/motif_annotated/${cell_type}_${TF_name}_${experiment_id}_${motif_str}.motifs.csv.gz --TF_name ${TF_name}"
# done

# # step 4
mkdir -p $FACTORBOOK_PATH/TF_summary
qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access14_summarize_motif_beds.py $FACTORBOOK_PATH/factorbook_MEME_motif_summary_with_chipseq_peaks_filtered_by_evalue_occurence.csv $FACTORBOOK_PATH/motif_annotated/ $FACTORBOOK_PATH/TF_summary/TF_summary_access1_final.csv --plot_dir ./factorbook_data/motif_annotated/plots/"






