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

    # doing calculation in GPU if available
    gpus = 0
    if torch.cuda.is_available(): gpus += 1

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
    
    if deterministic:
        set_seed(1)
        print('Setting determinisitc flags')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    figs_folder = f'{experiment_folder}/figs/'
    results_folder = f'{experiment_folder}/results/'
    ckpts_folder = f'{experiment_folder}/ckpts/'
    for folder in [experiment_folder,figs_folder, results_folder, ckpts_folder]:
        os.makedirs(folder, exist_ok=True)




    max_epochs = args.epochs

    loader_dict = dict(
        num_workers=4, batch_size=500,
        )

    train_dataset = dataset.DeconvNetDataset(
        f'{database_folder:}/training.npy')
    valid_dataset = dataset.DeconvNetDataset(
        f'{database_folder:}/validation.npy')
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,**loader_dict,shuffle=True)
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,**loader_dict)

    
    
    
    
    model = network.sampleConv2D()
    # displaying architecture on terminal
    print(f'\nNeural network architecture:\n\n{str(model)}\n\n')

    # explicitly initiating the weights
    for layer in model.children():
        try:
            torch.nn.init.kaiming_uniform_(layer.weight)
        except(AttributeError):
            pass # padding has no initialization
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpts_folder,
        filename='test-{epoch:04d}-{val_loss:.2f}',
        # save_best_only=True,
        # save_top_k=-1,
        verbose=True,
        monitor='val_loss',
        mode='min',
        period=max_epochs//10,
        save_last=True,
    )
    
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[network.PrintCallback(figs_folder)],
        checkpoint_callback=checkpoint_callback,
        gpus=gpus,
        progress_bar_refresh_rate=0,
        logger=None,
        deterministic=deterministic,
        )
    

    hparams = dict(
        experiment_folder=experiment_folder,
        results_folder=results_folder
    )
    module = network.DeconvNetModule(model,hparams)
    trainer.fit(
        module,
        train_dataloader=train_loader,
        val_dataloaders=valid_loader,
        )
    


    testing_dataset = dataset.DeconvNetDataset(
        f'{database_folder:}/testing.npy')
    benchmarks_dataset = dataset.DeconvNetDataset(
        f'{database_folder:}/benchmarks.npy')
    
    test_loader = torch.utils.data.DataLoader(
        testing_dataset,**loader_dict)
    benchmarks_loader = torch.utils.data.DataLoader(
        benchmarks_dataset,**loader_dict)

    print('Testing...\n')
    # testing the model
    results = trainer.test(
        ckpt_path=checkpoint_callback.best_model_path,
        test_dataloaders=benchmarks_loader,#test_loader,
        verbose=False)
    print(results)
    print('\nDone\n')

    print('#'*72)

