#!/bin/bash
#
# Sample shell file for creating a multi-frequency database
#

source ~/Commands/source_conda_initialize.sh
conda activate deconvnet

LIB_FOLDER='/home/daep/w.goncalves/dev/deeplearning/deconvnet'
export BEAMLIB_LIB_FOLDER='/home/daep/w.goncalves/dev/beamforming/beamlib'

# loop for several frequencies (octave bands central frequency)
for frequency in 1000 2000 4000 8000 16000
do
    # with non constant and constant source amplitudes
    for range in 10 0
    do
        # validation database
        python "${LIB_FOLDER}/generate.py" \
            -n=1000 -min=1 -max=10 -workers=20 \
            -range=${range} -frequency=${frequency} \
            -datafolder='./files/' \
            -filename="validation_${range}dB"
        # training database
        python "${LIB_FOLDER}/generate.py" \
            -n=5000 -min=1 -max=10 -workers=20 \
            -range=${range} -frequency=${frequency} \
            -datafolder='./files/' \
            -filename="training_${range}dB"
        # testing database
        python "${LIB_FOLDER}/generate.py" \
            -n=100 -min=1 -max=10 -workers=20 \
            -range=${range} -frequency=${frequency} \
            -datafolder='./files/' \
            -filename="testing_${range}dB"
    done
    
    # generating the benchmarks cases
    python "${LIB_FOLDER}/generate.py" \
        -workers=9 \
        -frequency=${frequency} \
        -datafolder='./files/' \
        -benchmarks

done
