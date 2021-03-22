# DeconvNet

Convolutional neural network used to deconvolute beamforming maps.

This work is a part of the POLA3 project.

Wagner Gonçalves Pinto


Example of script used to generate a database:

```shell
#!/bin/bash

LIB_FOLDER='/users/p20035/goncalve/dev/deeplearning/deconvnet'
export BEAMLIB_LIB_FOLDER='/users/p20035/goncalve/dev/beamforming/beamlib'

python "${LIB_FOLDER}/generate_database.py" \
    -n=100 -min=1 -max=1 -workers=9 -filename=testing
python "${LIB_FOLDER}/generate_database.py" \
    -n=500 -min=1 -max=1 -workers=9 -filename=validation
python "${LIB_FOLDER}/generate_database.py" \
    -n=1000 -min=1 -max=1 -workers=9 -filename=training
```

Example of script used to train the model:

```shell
#!/bin/bash

LIB_FOLDER='/users/p20035/goncalve/dev/deeplearning/deconvnet'

CUDA_VISIBLE_DEVICES=1 python "${LIB_FOLDER}/train.py" -epochs=50
```
