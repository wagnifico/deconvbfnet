#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 10 09:15:53 2021

@author: w.goncalves
"""


import matplotlib
matplotlib.use('Agg') # backend only
import matplotlib.pyplot as plt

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
    """ Plot a rectangular grid
    
    """
    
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
    
    return fig, ax, mappable


def add_colorbar(fig,mappable,label=None):
    """ Add colorbar to a figure for a given mappable """
    cbar = fig.colorbar(mappable, shrink=0.8,)
    cbar.ax.tick_params(labelsize=6)
    if label is not None:
        cbar.set_label(label, size=7)
    return cbar