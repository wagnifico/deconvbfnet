#!/bin/bash
#
# Sample shell file for training a model
#

source ${HOME}/commands/source_conda_initialize.sh
conda activate deconvnet

LIB_FOLDER="${HOME}/dev/deeplearning/deconvnet"
export BEAMLIB_LIB_FOLDER="${HOME}/dev/beamforming/beamlib"

database_name='Underbrink65_z1.2m_Uncoherent_1to0'
workers=20

case='test'
frequency=4000
range=0

frequency=$(printf "%05d" $frequency)

CUDA_VISIBLE_DEVICES=0 \
    python "${LIB_FOLDER}/train.py" \
        -experiment=${case} \
        -experiment_folder="./experiments/${case}" \
        -epochs=250 \
        -database_folder="../database/${database_name}/" \
        -database_format="{:}_${range}dB_f${frequency}Hz.npz" \
        -deterministic \
        2>&1 | tee "experiments/${case}/log.training_${case}"
