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
from torch.utils.data import Dataset

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback

import visualize


class sampleConv2D(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        layers = [
            nn.Conv2d(1, 16, kernel_size=5, padding=0),
            # nn.ReLU(inplace=True),
            nn.ReflectionPad2d(2),

            nn.Conv2d(16, 32, kernel_size=5, padding=0),
            # nn.ReLU(inplace=True),
            nn.ReflectionPad2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            # nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(64, 32, kernel_size=3, padding=0),
            # nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),

            nn.Conv2d(32, 16, kernel_size=3, padding=0),
            # nn.ReLU(inplace=True),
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
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        return optimizer
    
    def _eval(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        
        #loss = F.mse_loss(y_hat, y, reduction='mean')
        loss = F.l1_loss(y_hat, y, reduction='sum')
        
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


class DeconvNetDataset(Dataset):
    
    def __init__(self, filename):
        data_np = np.load(filename)
        
        n_cases, _, grid_nx, grid_y = data_np.shape
        
        # splitting the different cases
        # batch, (in, output), channel, nx, ny
        data_pt = torch.tensor(data_np, dtype=torch.float32)
        # adding extra dimension (single channel)
        data_pt = data_pt.unsqueeze(2)
        
        # norm = lambda X: (X - torch.mean(X))/torch.std(X)
        norm = lambda X: (X - torch.mean(X))/torch.max(torch.abs(X))
        
        # doing in a loop so I'm sure it works, later do it smarter
        for n in range(n_cases):
            data_pt[n,0,0,:,:] = norm(data_pt[n,0,0,:,:])
            
            # multiplying the source mqpping by the number of grid points
            # so the null solution is not advantageous?
            # data_pt[n,1,0,:,:] = data_pt[n,1,0,:,:]*torch.max(data_pt[n,0,0,:,:])
            
        self.data = data_pt
    
    def __len__(self):
        return self.data.shape[0]
    
    def __getitem__(self, idx):
        return self.data[idx,0], self.data[idx,1]

