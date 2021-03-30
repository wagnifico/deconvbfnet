#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Training script

Wagner
2021-03-15

"""

import os
import random
import argparse

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

import network
import visualize
import dataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed)
    
    
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-deterministic',action='store_true')
    parser.add_argument('-experiment_folder',default=None)
    parser.add_argument('-database_folder',default=None)
    parser.add_argument('-epochs',default=100,type=int)

    args = parser.parse_args()
    deterministic = args.deterministic
    # by default, consider the experiment folder as the directory where
    # the script was called
    experiment_folder = args.experiment_folder
    if experiment_folder is None:
        experiment_folder = os.getcwd()
    database_folder = args.database_folder
    if database_folder is None:
        database_folder = './database/'
    
    
    set_seed(1)
    if deterministic:
        print('Setting determinisitc flags')
        torch.set_deterministic(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    figs_folder = f'{experiment_folder}/figs/'
    result_folder = f'{experiment_folder}/result/'
    for folder in [figs_folder, result_folder]:
        os.makedirs(folder, exist_ok=True)

    max_epochs = args.epochs

    filename = f'{database_folder:}/training.npy'
    train_dataset = dataset.DeconvNetDataset(filename)
    filename = f'{database_folder:}/validation.npy'
    valid_dataset = dataset.DeconvNetDataset(filename)
    

    loader_dict = dict(
        num_workers=4, batch_size=500,
        )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,**loader_dict, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,**loader_dict)
    
    model = network.sampleConv2D()

    gpus = 0
    if torch.cuda.is_available(): gpus += 1
    
    # explicitly initiating the weights
    for layer in model.children():
        try:
            torch.nn.init.kaiming_uniform_(layer.weight)
        except(AttributeError):
            pass # padding has no initialization
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=f'{result_folder}',
        filename='test-{epoch:02d}-{val_loss:.2f}',
        # save_best_only=True,
        # save_top_k=0,
        verbose=True,
        monitor='val_loss',
        mode='min',
        period=10,
        save_last=True,
    )
    
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[network.PrintCallback(figs_folder)],
        checkpoint_callback=checkpoint_callback,
        gpus=gpus,
        progress_bar_refresh_rate=0,
        logger=None,
        deterministic=deterministic
        )
    
    module = network.DeconvNetModule(model)
    trainer.fit(
        module,
        train_dataloader=train_loader,
        val_dataloaders=valid_loader,
        )
    
    # visually evaluating the model for a sample case
    for sample_index in [10,20,30,40,50,100]:
        test_maps = train_dataset[sample_index]
        filename = f'{figs_folder:}/results_{sample_index:02d}.png'       
        beamforming_map, source_map = test_maps
        with torch.no_grad():
            deconvoluted_map = model(beamforming_map.unsqueeze(0))

        visualize.plot_evaluation(
            beamforming_map,source_map,deconvoluted_map,filename)

    # trainer.test()
    
    print("#"*72)

