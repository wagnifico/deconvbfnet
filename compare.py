#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Script for comparing model with classical deconvolution methods
It uses Beamlib implementations

Wagner
2021-04-01

"""

import os
import sys
import yaml

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.environ['BEAMLIB_LIB_FOLDER'])
import beamlib

import network

if __name__ == '__main__':

    scan_grid_n = 21
    grid_points = scan_grid_n*scan_grid_n


    # Defining the microphone array
    # Underbrink with 65 microphones, placed at 1.2 meters from
    # the focal plan
    array = beamlib.arrays.Underbrink(
        Na=8, Nm=8, v=5*np.pi/16, r0=0.1, rmax=0.5,
        array_center=[0,0], z=1.2, center_mic=True,
        )
    
    # Defining the the scanning grid
    # Uniform square mesh, from -0.5 to 0.5 with 15 points on each side
    grid = beamlib.scan.Uniform(
        n=scan_grid_n,x=[-0.5,0.5],y=[-0.5,0.5],z=0.0)

    method_args = dict(array=array,grid=grid,frequency=2000)
    
    # loading the neural network and loading the checkpoint with
    # the optimized weights
    experiment_folder = './ReplicationPad2d'
    ckpts_folder = experiment_folder + '/ckpts'
    with open(experiment_folder + '/parameters.yaml') as file:
        parameters = yaml.load(file, Loader=yaml.FullLoader)
    net = network.sampleConv2D(**parameters)
    # displaying architecture on terminal
    # net.summary()
    model = network.DeconvNetModule.load_from_checkpoint(
        ckpts_folder+'/last.ckpt',net=net)
    model.eval()


    # loop for several deconvolutio techniques
    database_folder = './database/'
    for case_name in ('benchmarks','random'):

        filename  = f'{database_folder:}/{case_name:}.npy'
        database = np.load(filename)

        filename  = f'{database_folder:}/{case_name:}_CSM.npy'
        CSMs = np.load(filename)

        fig, axs = plt.subplots(
            nrows=1,ncols=4,figsize=(20/2.54,6/2.4),
            sharex=True,sharey=True,
            constrained_layout=True)

        beamforming_map = database[0,1,:,:]
        source_map = database[0,1,:,:]

        source_map = source_map.reshape((grid_points,1))
        # selecting the sources location based on the map and the grid
        
        list_positions = np.arange(np.size(source_map))
        list_positions = np.expand_dims(list_positions,-1)

        sources_index = list_positions[source_map > 0]
        print(sources_index)

        sources = np.array([grid.coordinates[s,:] for s in sources_index])

        CSM = CSMs[0,:,:]

        # normalizing the input, as done on preprocessing
        nn_input = torch.tensor(
            beamforming_map,dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        nn_input = (nn_input - torch.mean(nn_input))/torch.max(torch.abs(nn_input))
        nn_map = model.net(nn_input)

        nn_map = nn_map[0,0,:,:].detach().numpy()
        
        
        ax = axs[-1]
        _, _, mappable = beamlib.visualize.surface.plot_grid(
            grid.x,grid.y,nn_map,ax=ax)
        cbar = beamlib.visualize.surface.add_colorbar(
            fig, mappable, ax=ax)
        # defining the colomap/colorbar limits
        mappable.set_clim([0,1])
        ax.plot(sources[:,0],sources[:,1],'xg')
        ax.set_title('CNN', size=7)

        for method, ax in zip(
                [beamlib.imaging.ConventionalBF(**method_args),
                beamlib.imaging.DAMAS(**method_args),
                beamlib.imaging.CLEAN_SC(**method_args),
                ],
                axs[:-1]
            ):
            # performing the beamforming calculation
            beamforming_map = method.solve(CSM)
        
            # plotting the result
            _, _, mappable = beamlib.visualize.surface.plot_grid(
                grid.x,grid.y,method.level,ax=ax)
            
            # plotting the array of microphones and the sources positions
            array.plot(ax=ax)
            #sound.plot(ax=ax)
            ax.plot(sources[:,0],sources[:,1],'xg')

            # defining the colomap/colorbar limits
            mappable.set_clim([-15,0])
            
            ax.set_title(method.name, size=7)
        
        cbar = beamlib.visualize.surface.add_colorbar(
            fig, mappable, label=r'$\Delta$ source power, dB', ax=ax)



        


        fig.savefig('test.png',dpi=350)