#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 10 09:15:53 2021

@author: w.goncalves
"""

import numpy as np

import matplotlib
matplotlib.use('Agg') # backend only
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

FIGURE_SIZE=(8/2.54,6/2.4)

def plot_convergence(epochs,train_loss,val_loss):
    """ creating a plot with the convergence
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE,constrained_layout=True)
    
    ax.plot(epochs,train_loss,'-k',label='train')
    ax.plot(epochs,val_loss,':r',label='valid')
    
    ax.set_yscale('log')
    
    ax.set_xlabel('epochs', fontsize=7)
    ax.set_ylabel('loss', fontsize=7)
    ax.tick_params(axis='both', which='major', labelsize=6)
    ax.tick_params(axis='both', which='minor', labelsize=5)
    
    ax.legend(fontsize=6)
    ax.grid(True, which='both', linewidth=.5, alpha=.5, color='gray')
    
    return fig, ax


def plot_grid(X, Y, A):
    """ Plot array A as a rectangular grid
    
    """
    
    scan_grid_n = A.shape[-1]
    grid_x, grid_y = X[0,:], Y[:,0]
    dx, dy = grid_x[1]-grid_x[0], grid_y[1]-grid_y[0]
    x_grid_limits = np.arange(grid_x[0]+dx/2,grid_x[-1]-dx/2,step=dx)
    y_grid_limits = np.arange(grid_y[0]+dy/2,grid_y[-1]-dy/2,step=dy)
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZE,constrained_layout=True)
    ax.set_aspect(1.0)
    mappable = ax.pcolormesh(
        X,Y,A,
        shading='nearest',
        cmap='hot_r',
        edgecolors='gray',
        linewidths=.5,
        )
    ax.tick_params(axis='both', which='major', labelsize=6)
    
    mappable = ax.imshow(
        A.reshape(scan_grid_n,scan_grid_n),
        interpolation='none',
        cmap='hot_r',
        extent=[grid_x[0]-dx/2,grid_x[-1]+dx/2,
                grid_y[0]-dy/2,grid_y[-1]+dy/2],
        origin='lower',
        vmin=-15, vmax=0,
        )
    
    ax.xaxis.set_minor_locator(FixedLocator(x_grid_limits))
    ax.yaxis.set_minor_locator(FixedLocator(y_grid_limits))
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=6)
    ax.tick_params(axis='both', which='minor', size=0)
    
    
    return fig, ax, mappable


def add_colorbar(fig,mappable,label=None):
    """ Add colorbar to a figure for a given mappable """
    cbar = fig.colorbar(mappable, shrink=0.8,)
    cbar.ax.tick_params(labelsize=6)
    if label is not None:
        cbar.set_label(label, size=7)
    return cbar