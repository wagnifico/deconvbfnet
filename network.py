#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  9 10:11:59 2021

@author: w.goncalves


Simple convolutional neural network to be used to deconvolute beamforming
maps

Neural network and callbacks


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
        
        layers = [
            nn.Conv2d(1, 16, kernel_size=5, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(2),

            nn.Conv2d(16, 32, kernel_size=5, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(64, 32, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(32, 16, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(16, 8, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(8, 1, kernel_size=1, padding=0),
        ]
        
        self.encode = nn.Sequential(*layers)

    def forward(self, x):
        return self.encode(x)

        # normalizing!
        # y = self.encode(x)
        # return y/torch.max(torch.abs(y))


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
            trainer.logged_metrics['train_loss'].cpu(),# seding to cpu!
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
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.loss = torch.nn.HingeEmbeddingLoss(reduction='mean')
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        return optimizer
    
    def _eval(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        
        #loss = F.mse_loss(y_hat, y, reduction='mean')
        # loss = F.l1_loss(y_hat, y, reduction='sum')
        loss = self.loss(y_hat, y)
        
        # inversing the objective to calculate the loss
        # ref_value = torch.max(y)
        # idx_ref = torch.argmax(y)
        # y[y < ref_value] = ref_value/y
        # y[idx_ref] = (1-ref_value)/ref_value
        
        # ref_value = torch.max(y_hat)
        # idx_ref = torch.argmax(y_hat)
        # y_hat[y_hat < ref_value] = ref_value/y_hat
        # y_hat[idx_ref] = (1-ref_value)/ref_value
        
        # loss = F.mse_loss(y_hat, y, reduction='mean')
        
        
        
        # inverse as error?
        # penalizing for the zeros and not for the ones!
        
        return loss
    
    def training_step(self, batch, batch_idx):
        loss = self._eval(batch, batch_idx)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        loss = self._eval(batch, batch_idx)
        self.log('val_loss', loss)
        return loss


