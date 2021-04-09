#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Testing script

"""

import os
import argparse
import yaml

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

import deconvnetlib
deconvnetlib.tools.check_version()


def evaluate_model(model,data,name=None,plot=True,epsilon=1e-1):
    """ Evaluating the model for a given database
    
    ARGUMENTS
    ----------

        data: a numpy array with a set of inputs and outputs, format , or 
            a path to numpy file (*.npy) with the data.

        name: string with the name to be used when saving the files. Optional,
            default is `None`, considers either the filename if `data` is
            a path and `test` otherwise.

        plot: boolean defining to plot the comparisons. Optional, default
            is `True`.

        epsilon: threshold for defining a point in a map as a source. Used to
            compare the number of expected and estimated sources. Optional,
            default is 0.01 .
        
    RETURNS
    ----------

        losses: tensor with the loss for each item of the batch.
        
        count_target: tensor with the number of sources in the target map.

        count_estimation: tensor with the number of sources in the
            deconvoluted map.

        ratios: tensor with ratio between the target and estimated number
            of sources.

    """

    # extracting the casename from the filename
    data_set = deconvnetlib.dataset.DeconvNetDataset(data)

    if name is None:
        if type(data) is str:
            name = data.split('/')[-1].replace('.npy','')
        else:
            name = 'test'
    print(f'\nEvaluating: {name:} ...\n')
    
    result_file_format = 'result_' + name + '_{:06d}'

    # considering big batch such as to get all cases
    data_loader = torch.utils.data.DataLoader(
        data_set,num_workers=4,batch_size=500)

    for batch in data_loader:
        x, y = batch
        y_hat = model.net(x)
        loss = model.loss(y_hat, y)

        # calculating the loss for every individual case
        losses = torch.zeros(x.shape[0])
        count_target = losses.clone()
        count_estimation = losses.clone()

        for i, (target, estimation) in enumerate(zip(y,y_hat)):
            losses[i] = model.loss(
                estimation.unsqueeze(0), target.unsqueeze(0)
            )
            # ratio between the number of estimated sources and the number
            # of effective number of sources in the target map
            count_target[i] = int(torch.sum(target > epsilon))
            count_estimation[i] = int(torch.sum(estimation > epsilon))
            
        # generating a figure with the source map (target), beamforming
        # map (input) and deconvoluted map (output)
        if plot:
            fig, ax = deconvnetlib.visualize.plot_evaluation(
                x, y, y_hat,
                filename=model.hparams["results_folder"]+'/'+result_file_format)
    
    ratios = count_estimation/count_target
    
    print(f'\nDone\n')

    return losses, count_target, count_estimation, ratios


if __name__ == '__main__':

    # doing calculation in GPU if available
    gpus = 0
    if torch.cuda.is_available(): gpus += 1

    parser = argparse.ArgumentParser()
    parser.add_argument('-parameters',default=None)
    parser.add_argument('-experiment_folder',default=None)
    parser.add_argument('-database_folder',default=None)
    parser.add_argument('-database_format',default=None)

    args = parser.parse_args()

    database_folder = args.database_folder
    if database_folder is None: database_folder = './database/'
    database_format = args.database_format
    if database_format is None: database_format = '{:}.npy'

    model, parameters, folders = deconvnetlib.loader.load_model(
        args.experiment_folder,args.parameters,
        checkpoint_file=None,verbose=True)
    experiment_folder = folders['exp']

    for case_name in ('benchmarks','random'):
        filename = f'{database_folder:}/' + database_format.format(case_name)
        losses, count_target, count_estimation, ratios = evaluate_model(
            model,filename,plot=True)

        result_file = f'{experiment_folder}/test.{case_name}.csv'
        with open(result_file,'w') as f:
            f.write('{:>5},{:>12},{:>8},{:>8},{:>8}\n'.format(
                '#','loss','target','output','ratio')
            )
            for ind, (loss, tar, est, ratio) in enumerate(
                zip(losses, count_target, count_estimation, ratios)
            ):
                f.write(
                    f'{ind:05d},{loss:12.4e},{int(tar):8d},'
                    f'{int(est):8d},{ratio:8.2f}\n'
                    )
        
        with open(result_file,'r') as f:
            print(f.read())
            print('\n')