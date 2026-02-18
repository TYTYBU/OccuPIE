#!/bin/bash -l

PROJ_PATH=/net/bgm/sherwood
BAM_PATH=$PROJ_PATH/UltimaGen_datasets/bulkATACseq/bowtie2_out/bam/merged/all/best_quality
SCRIPT_PATH=$PROJ_PATH/ACCESS_v2/scripts
FACTORBOOK_PATH=$PROJ_PATH/factorbook_data
MOTIF_FEATURE_PATH=$FACTORBOOK_PATH/UltimaGen/motif_features_v3
H5_PATH=$PROJ_PATH/UltimaGen_datasets/bulkATACseq/trainingSet_3stateModel_v3
MODEL_PATH=$FACTORBOOK_PATH/UltimaGen/model_3stateModel_v3

ENV_SETTING="eval \"\$(/net/apps/conda/miniconda3/bin/conda shell.bash hook)\" && conda activate access"
qsub_options="-N create_trainingSet_3stateModel -b y -j y -q all.q@compute-0-0,all.q@compute-0-1 -wd /net/bgm/sherwood -o /net/bgm/sherwood/job_out -pe serial 16"


qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States_test.py $H5_PATH/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3stateModels.option2.pdf"
qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States_test.py $H5_PATH/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3stateModels.option2.pdf"
qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States_test.py $H5_PATH/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3stateModels.option2.pdf"


qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States.py $H5_PATH/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_BHLHE40_ENCSR000EDT_GCACGTGACB__3stateModels.option1.pdf"
qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States.py $H5_PATH/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_CTCF_ENCSR000BIE_VBRSYGCCMYCTGSTGGC__3stateModels.option1.pdf"
qsub $qsub_options "$ENV_SETTING && python $SCRIPT_PATH/access3_fitModel_3States.py $H5_PATH/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3readTypes_oneHot.h5 --corr pearson --lambda_read 1 --lambda_rank 1 --margin 0 --out_model $MODEL_PATH/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3stateModels.keras --plot_out $MODEL_PATH/plots/HepG2_NRF1_ENCSR853ADA_CWSTGCGCATGCGCV__3stateModels.option1.pdf"



