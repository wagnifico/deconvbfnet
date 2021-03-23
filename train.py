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
        
        beamforming_map = test_maps[0].detach().cpu().numpy()
        source_map = test_maps[1].detach().cpu().numpy()
        
        model.eval()
        with torch.no_grad():
            deconvoluted_map = model(test_maps[0].unsqueeze(0)).detach().cpu().numpy()
        
        
        scan_grid_n = 20
        scan_grid_shape = [scan_grid_n,scan_grid_n]
        number_scan_points = scan_grid_n*scan_grid_n
        scan_x = np.linspace(-0.5,0.5,num=scan_grid_n)
        scan_y = scan_x.copy()
        scan_X, scan_Y = np.meshgrid(scan_x,scan_y)
        
        
        fig, ax, beam_mesh = visualize.plot_grid(
                scan_X,scan_Y,
                source_map.reshape((scan_grid_n,scan_grid_n))
                )
        visualize.add_colorbar(fig,beam_mesh,label='source map')
        fig.savefig(
            f'{figs_folder:}/sample_objective{sample_index:02d}.png',dpi=300)
        
        
        fig, ax, beam_mesh = visualize.plot_grid(
                scan_X,scan_Y,
                beamforming_map.reshape((scan_grid_n,scan_grid_n))
                )
        visualize.add_colorbar(
            fig,beam_mesh,label='normalized beamforming map')
        fig.savefig(
            f'{figs_folder:}/sample_input{sample_index:02d}.png',dpi=300)
        
        
        fig, ax, beam_mesh = visualize.plot_grid(
                scan_X,scan_Y,
                deconvoluted_map.reshape((scan_grid_n,scan_grid_n))
                )
        visualize.add_colorbar(
            fig,beam_mesh,label='deconvoluted beamforming map')
        fig.savefig(
            f'{figs_folder:}/sample_result_raw{sample_index:02d}.png',dpi=300)
        # forcing 0 to 1 colormap limits so it is the same as the objective
        beam_mesh.set_clim(0,1)
        fig.savefig(
            f'{figs_folder:}/sample_result{sample_index:02d}.png',dpi=300)
    
    # trainer.test()
    
    
    
    
    

    print("#"*72)

