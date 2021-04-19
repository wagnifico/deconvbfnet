# DeconvNet

Convolutional neural network used to deconvolute beamforming maps.

![](images/sample_comparison_Underbrink_s10_f2000Hz.png)

This work is a part of the POLA3 project.

Wagner Gonçalves Pinto

## Installation

File `conda_env.yml` contains the list and versions of the packages used by the library.

To install all dependencies, one may use [conda](https://anaconda.org/):

```shell
conda env create -f conda_env.yml --verbose
```

## Generating the database

Example of script used to generate a database (system environment variables `LIB_FOLDER` and `BEAMLIB_LIB_FOLDER` indicate the path to this library and to the [Beamlib library](https://gitlab.com/daep-ia/beamlib), and must be adapted for each machine):

```shell
#!/bin/bash

conda activate deconvnet

LIB_FOLDER='/users/p20035/goncalve/dev/deeplearning/deconvnet'
export BEAMLIB_LIB_FOLDER='/users/p20035/goncalve/dev/beamforming/beamlib'

python "${LIB_FOLDER}/generate.py" \
    -n=100 -min=1 -max=1 -workers=9 -filename=testing
python "${LIB_FOLDER}/generate.py" \
    -n=500 -min=1 -max=1 -workers=9 -filename=validation
python "${LIB_FOLDER}/generate.py" \
    -n=1000 -min=1 -max=1 -workers=9 -filename=training
```

## Training

Example of script used to train the model:

```shell
#!/bin/bash

conda activate deconvnet

LIB_FOLDER='/users/p20035/goncalve/dev/deeplearning/deconvnet'

CUDA_VISIBLE_DEVICES=1 python "${LIB_FOLDER}/train.py" -epochs=50
```
