#!/bin/bash -l

PROJ_PATH=/net/bgm/sherwood/NGS_analysis_proj
SCRIPT_PATH=/net/bgm/sherwood/ACCESS_v2/scripts/
SCRIPT_PATH_2=/net/home/tianyu/Tian_script
SCRIPT_PATH_3=/net/bgm/sherwood/UltimaGen_scripts
qsub_options="-N find_adjacent_motifs -b y -j y -q all.q@compute-0-0,all.q@compute-0-1,all.q@compute-0-2 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out -pe serial 1"
ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"

FACTORBOOK_PATH=/net/bgm/sherwood/factorbook_data
MOTIF_PATH=$FACTORBOOK_PATH/motif_annotated
ADJ_PAIR_PATH=$FACTORBOOK_PATH/adjacent_motif_pairs


TF_summary=$FACTORBOOK_PATH/TF_summary/TF_summary_access1_final.csv
mkdir -p $ADJ_PAIR_PATH

[ ! -f $TF_summary ] && { echo "$TF_summary file not found"; exit 99; }
tail -n +2 "$TF_summary" | while IFS=',' read -r TF_name cell_type experiment_id e_value occurence motif_str rest
do
    if [ "$cell_type" == "HepG2" ]; then
        # plt_fname="$PREDEFINED_LABEL_PATH/plots/${cell_type}_${TF_name}_${motif_str}.predefined_labels.pdf"
        # if [ ! -f "$plt_fname" ]; then
        #     echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
    	#     qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/create_trainingSet_3stateModel_v3.py $BAM_PATH/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam $GENOME_PATH/hg38_core.fa $MOTIF_FEATURE_PATH $cell_type $TF_name $motif_str $H5_PATH --predefined_labels_outDir $PREDEFINED_LABEL_PATH"
        # fi

        echo "cell type: $cell_type, TF name: $TF_name, motif string: $motif_str"
        qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/find_adjacent_motifs.py $MOTIF_PATH $cell_type $TF_name $ADJ_PAIR_PATH --min_dist 1 --max_dist 100"
    fi
done









