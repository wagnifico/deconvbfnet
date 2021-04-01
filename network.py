#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple convolutional neural network to be used to deconvolute
beamforming maps

Neural network architecture and callbacks

Wagner
2021-03-09

"""

import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

import visualize


class sampleConv2D(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        selected_pad = nn.ZeroPad2d(1)
        # selected_pad = nn.ReplicationPad2d(1)
        # selected_pad = nn.ReflectionPad2d(1)

        layers = [

            nn.Conv2d(1, 16, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(16, 32, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(64, 32, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(32, 16, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(16, 8, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            selected_pad,

            nn.Conv2d(8, 1, kernel_size=1, padding=0),
        ]
        
        self.encode = nn.Sequential(*layers)

    def forward(self, x):
        return self.encode(x)


class PrintCallback(Callback):
    
    def __init__(self, folder):
        self.destination_folder = folder
    
    def on_train_start(self, trainer, pl_module):
        print('\nstart\n')
        print('{:^8} {:^16} {:^16}'.format(
            'epoch', 'train_loss', 'val_loss'))
        self.convergence = []
    
    def on_train_epoch_end(self, trainer, pl_module, outputs):
        values = [
            pl_module.current_epoch, 
            trainer.logged_metrics['train_loss'].cpu(), # seding to cpu!
            trainer.logged_metrics['val_loss'].cpu(),
            ]
        print('  {:06d} {:16.8e} {:16.8e}'.format(*values))
        self.convergence.append(values)
    
    def on_train_end(self, trainer, pl_module):
        values = np.array(self.convergence)
        fig, ax = visualize.plot_convergence(
            values[:,0],values[:,1],values[:,2])
        
        fig.savefig(
            f'{self.destination_folder:}/graph_convergence.png',dpi=300)
        print('\nend\n')


class DeconvNetModule(pl.LightningModule):
    """

    hparams: paramereters

    """
    def __init__(self, model,hparams):
        super().__init__()
        self.hparams = hparams
        self.model = model
        self.loss = torch.nn.MSELoss(reduction='mean')
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=1e-3,
            weight_decay=0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min',
            factor=0.1, patience=10,
            threshold=0.0001, threshold_mode='rel',
            cooldown=0, min_lr=0, eps=1e-08,
            verbose=True)
        return dict(
            optimizer=optimizer,scheduler=scheduler,monitor='train_loss')
    
    def _eval(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.loss(y_hat, y)
        return loss
    
    def training_step(self, batch, batch_idx):
        loss = self._eval(batch, batch_idx)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        loss = self._eval(batch, batch_idx)
        self.log('val_loss', loss)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.loss(y_hat, y)
        
        fig, ax = visualize.plot_evaluation(
            x,y,y_hat,
            filename=self.hparams["results_folder"]+'/test_result_{:06d}')
            
        return loss