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

FIGURE_SIZE=(8/2.54,6/2.54)
FIGURE_SIZE_LARGE=(18/2.54,5/2.54)

def plot_convergence(epochs,train_loss,val_loss):
    """ Creating a plot with the convergence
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


def plot_grid(X, Y, A, ax=None):
    """ Plot array A as a rectangular grid
    
    """
    
    scan_grid_n = A.shape[-1]
    grid_x, grid_y = X[0,:], Y[:,0]
    dx, dy = grid_x[1]-grid_x[0], grid_y[1]-grid_y[0]
    x_grid_limits = np.arange(grid_x[0]+dx/2,grid_x[-1]-dx/2,step=dx)
    y_grid_limits = np.arange(grid_y[0]+dy/2,grid_y[-1]-dy/2,step=dy)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE,constrained_layout=True)
    else:
        fig = plt.gcf()

    ax.set_aspect(1.0)
    ax.tick_params(axis='both', which='major', labelsize=6)
    
    mappable = ax.imshow(
        A.reshape(scan_grid_n,scan_grid_n),
        interpolation='none',
        cmap='hot_r',
        extent=[grid_x[0]-dx/2,grid_x[-1]+dx/2,
                grid_y[0]-dy/2,grid_y[-1]+dy/2],
        origin='lower',
        )
    
    ax.xaxis.set_minor_locator(FixedLocator(x_grid_limits))
    ax.yaxis.set_minor_locator(FixedLocator(y_grid_limits))
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=6)
    ax.tick_params(axis='both', which='minor', size=0)
    
    return fig, ax, mappable


def add_colorbar(fig,mappable,ax=None,label=None,**kwargs):
    """ Add colorbar to a figure for a given mappable
    
    
        kwargs: colorbar args
    
     """

    if ax is None:
        ax = plt.gca()

    cbar = fig.colorbar(mappable, ax=ax, **kwargs,)

    cbar.ax.tick_params(labelsize=6)
    if label is not None:
        cbar.set_label(label, size=7)

    return cbar


def plot_evaluation(x,y,y_hat,filename):
    """ Creating a plot with input, target and output maps
    """
    fig, axs = plt.subplots(
        nrows=1,ncols=3,
        figsize=FIGURE_SIZE_LARGE,
        constrained_layout=True
        )

    scan_grid_n = x.shape[-1]

    # sending to the CPU and reshaping to 2D arrays
    prepare_to_plot = lambda a: a.detach().cpu().numpy().reshape(
        (scan_grid_n,scan_grid_n))

    source_map = prepare_to_plot(y)
    beamforming_map = prepare_to_plot(x)
    deconvoluted_map = prepare_to_plot(y_hat)
    
    scan_grid_shape = [scan_grid_n,scan_grid_n]
    number_scan_points = scan_grid_n*scan_grid_n
    scan_x = np.linspace(-0.5,0.5,num=scan_grid_n)
    scan_y = scan_x.copy()
    scan_X, scan_Y = np.meshgrid(scan_x,scan_y)
    
    _, _, source_image = plot_grid(
            scan_X,scan_Y,source_map,
            ax=axs[0],
            )
    add_colorbar(
        fig,source_image,label='source map',ax=axs[0],
        shrink=0.5)

    _, _, bf_image = plot_grid(
            scan_X,scan_Y,beamforming_map,
            ax=axs[1],
            )
    add_colorbar(
        fig,bf_image,label='beamforming map',ax=axs[1],
        shrink=0.5)

    _, _, output_image = plot_grid(
            scan_X,scan_Y,deconvoluted_map,
            ax=axs[2],
            )
    add_colorbar(
        fig,output_image,label='deconvoluted map',ax=axs[2],
        shrink=0.5)

    fig.savefig(filename,dpi=300)

    return fig, axs