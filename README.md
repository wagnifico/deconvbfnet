# DeconvNet

Convolutional neural network used to deconvolute beamforming maps.

<table border="1" align="center">
  <thead>
    <tr>
      <th style="background-color:#82afbd" colspan="6" align="center">Example of deconvoluted map obtained with classical methods and with the convolutional neural network (CNN)</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color:#a6e4f7">
      <td align="center">frequency</td>
      <td align="center"><em>CBF</em></td>
      <td align="center"><em>DAMAS</em></td>
      <td align="center"><em>CLEAN-SC</em></td>
      <td align="center"><em>CNN</em></td>
      <td align="center"></td>
    </tr>
    <tr>
      <td align="center">1 kHz</td>
      <td align="center"><img alt="Conventional beamforming map, 1 kHz" src="./images/cropped_sample_map_f01000Hz_CBF_withSources.png" height="250"/></td>
      <td align="center"><img alt="DAMAS map, 1 kHz" src="./images/cropped_sample_map_f01000Hz_DAMAS_withSources.png" height="250"/></td>
      <td align="center"><img alt="CLEAN-SC map, 1 kHz" src="./images/cropped_sample_map_f01000Hz_CLEAN-SC_withSources.png" height="250"/></td>
      <td align="center"><img alt="CNN map, 1 kHz" src="./images/cropped_sample_map_f01000Hz_CNN_withSources.png" height="250"/></td>
      <td align="center"><img alt="colorbar, 1 kHz" src="./images/colorbar_f01000.png" height="250"/></td>
    </tr>
    <tr>
      <td align="center">4 kHz</td>
      <td align="center"><img alt="Conventional beamforming map, 4 kHz" src="./images/cropped_sample_map_f04000Hz_CBF_withSources.png" height="250"/></td>
      <td align="center"><img alt="DAMAS map, 4 kHz" src="./images/cropped_sample_map_f04000Hz_DAMAS_withSources.png" height="250"/></td>
      <td align="center"><img alt="CLEAN-SC map, 4 kHz" src="./images/cropped_sample_map_f04000Hz_CLEAN-SC_withSources.png" height="250"/></td>
      <td align="center"><img alt="CNN map, 4 kHz" src="./images/cropped_sample_map_f04000Hz_CNN_withSources.png" height="250"/></td>
      <td align="center"><img alt="colorbar, 4 kHz" src="./images/colorbar_f04000.png" height="250"/></td>
    </tr>
    <tr>
      <td align="center">16 kHz</td>
      <td align="center"><img alt="Conventional beamforming map, 16 kHz" src="./images/cropped_sample_map_f16000Hz_CBF_withSources.png" height="250"/></td>
      <td align="center"><img alt="DAMAS map, 16 kHz" src="./images/cropped_sample_map_f16000Hz_DAMAS_withSources.png" height="250"/></td>
      <td align="center"><img alt="CLEAN-SC map, 16 kHz" src="./images/cropped_sample_map_f16000Hz_CLEAN-SC_withSources.png" height="250"/></td>
      <td align="center"><img alt="CNN map, 16 kHz" src="./images/cropped_sample_map_f16000Hz_CNN_withSources.png" height="250"/></td>
      <td align="center"><img alt="colorbar, 16 kHz" src="./images/colorbar_f16000.png" height="250"/></td>
    </tr>
  </tbody>
</table>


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

LIB_FOLDER="${HOME}/dev/deeplearning/deconvnet"
export BEAMLIB_LIB_FOLDER="${HOME}/dev/beamforming/beamlib"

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

LIB_FOLDER="${HOME}/dev/deeplearning/deconvnet"

CUDA_VISIBLE_DEVICES=1 python "${LIB_FOLDER}/train.py" -epochs=50
```
