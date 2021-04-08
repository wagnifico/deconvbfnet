#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Script for comparing model with classical deconvolution methods
It uses Beamlib implementations of the deconvolution methods

"""

import os
import sys
import yaml
import argparse
import functools
import multiprocessing
import multiprocessing.managers

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.environ['BEAMLIB_LIB_FOLDER'])
import beamlib
import deconvnetlib


def compare_methods(
    indexes,shared_bf_maps,shared_source_maps,
    shared_nn_maps,shared_CSMs):
    """ Function for comparing classical deconvolution methods and NN
    
    It produces images with the classical beamforming map, the DAMAS and
    CLEAN-SC maps and the NN output map. To call it, SharedArr instances of 
    database and NN results are necessary

    """

    current_proc = multiprocessing.current_process()
    
    beamforming_maps = shared_bf_maps.read()
    source_maps = shared_source_maps.read()
    nn_maps = shared_nn_maps.read()
    CSMs = shared_CSMs.read()

    fig, axs = plt.subplots(
        nrows=1,ncols=4,figsize=(17.5/2.54,5/2.4),
        sharex=True,sharey=True,
        constrained_layout=True
        )

    counter = 0
    for case_ind in indexes:

        source_map = source_maps[case_ind,:,:].reshape((grid_points,1))
        nn_map = nn_maps[case_ind,0,:,:]
        CSM = CSMs[case_ind]

        # selecting the sources location based on the map and the grid
        list_positions = np.arange(np.size(source_map))
        list_positions = np.expand_dims(list_positions,-1)

        sources_index = list_positions[source_map > 0]
        sources = np.array(
            [grid.coordinates[s,:] for s in sources_index])

        ax = axs[-1]

        if counter == 0:
            _, _, image_CNN = beamlib.visualize.surface.plot_grid(
                grid.x,grid.y,nn_map,ax=ax)
            cbar = beamlib.visualize.surface.add_colorbar(
                fig, image_CNN, ax=ax, shrink=0.4, fraction=0.04,)
            
            # defining the colomap/colorbar limits
            image_CNN.set_clim([0,1])
            sources_CNN = ax.plot(
                sources[:,0],sources[:,1],'xg',
                linewidth=0.5,markersize=2.5)[0]
            ax.set_title('CNN', size=7)

            # list to store the classical deconvolution methods images
            # and sources plots
            image_convs, sources_convs = [], []
        else:
            image_CNN.set_data(nn_map)
            sources_CNN.set_data(sources[:,0],sources[:,1])


        method_ind = 0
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
            if counter == 0:
                _, _, mappable = beamlib.visualize.surface.plot_grid(
                    grid.x,grid.y,method.level,ax=ax)
                image_convs.append(mappable)

                # plotting the sources positions
                sources_convs.append(
                    ax.plot(
                        sources[:,0],sources[:,1],'xg',
                        linewidth=0.5,markersize=2.5)[0]
                )

                # defining the colomap/colorbar limits
                mappable.set_clim([-15,0])
                
                ax.set_title(method.name, size=7)
            else:
                image_convs[method_ind].set_data(
                    method.level.reshape(scan_grid_n,scan_grid_n))
                sources_convs[method_ind].set_data(
                    sources[:,0],sources[:,1])
                method_ind += 1

        if counter == 0:
            cbar = beamlib.visualize.surface.add_colorbar(
                fig, image_convs[-1],
                label=r'$\Delta$ source power, dB',
                ax=ax, shrink=0.4, fraction=0.04,)

        figure_filename = \
            f'{results_folder:}/comparison_{case_name:}_{case_ind:06d}.png'
        print(f'{current_proc._identity[0]} - {figure_filename}')
        fig.savefig(figure_filename, dpi=400)

        counter += 1


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-parameters',default=None)
    parser.add_argument('-experiment_folder',default=None)
    parser.add_argument('-database_folder',default=None)
    parser.add_argument('-num_workers',default=10,type=int)

    args = parser.parse_args()

    experiment_folder = args.experiment_folder
    if experiment_folder is None:
        experiment_folder = os.getcwd() + '/' + experiment
    
    # by default, consider the sample parameters file
    parameters = args.parameters
    if not isinstance(parameters, dict):
        if parameters is None:
            parameters_file = library_folder + '/parameters.yaml'
        else:
            parameters_file = parameters
        with open(parameters_file) as file:
            parameters = yaml.load(file, Loader=yaml.FullLoader)
    database_folder = args.database_folder
    if database_folder is None:
        database_folder = os.getcwd() + '/database/'

    number_workers = args.num_workers

    scan_grid_n = parameters['shape'][0]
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
    ckpts_folder = experiment_folder + '/ckpts'
    results_folder = experiment_folder + '/results'

    with open(experiment_folder + '/parameters.yaml') as file:
        parameters = yaml.load(file, Loader=yaml.FullLoader)
    net = deconvnetlib.network.sampleConv2D(**parameters)
    # displaying architecture on terminal
    net.summary()

    model = deconvnetlib.network.DeconvNetModule.load_from_checkpoint(
        ckpts_folder+'/best.ckpt',net=net)
    model.eval()


    # loop for several deconvolutio techniques
    database_folder = './database/'
    for case_name in ('benchmarks','random'):

        filename  = f'{database_folder:}/{case_name:}.npy'
        database = np.load(filename)

        beamforming_maps = database[:,0,:,:]
        source_maps = database[:,1,:,:]

        filename  = f'{database_folder:}/{case_name:}_CSM.npy'
        CSMs = np.load(filename)

        # using the database tensors as is to eval the model only once
        nn_input = torch.tensor(
            beamforming_maps,dtype=torch.float32).unsqueeze(1)
        nn_maps = model.net(nn_input)
        nn_maps = nn_maps.detach().numpy()

        number_cases = database.shape[0]

        list_cases = deconvnetlib.tools.split_cases(
            number_cases,number_workers,cumulative=True)
        
        print('\nEvaluating in parallel...')
        print(f'number of cases: {number_cases:d}')
        print(f'number of workers: {number_workers:d}')
        print('cases per worker:\n')
        for index_worker, cases in enumerate(list_cases):
            print(f'{index_worker} ({cases})')
        print('\n')

        with multiprocessing.managers.SharedMemoryManager() as smm:
            # sharing variables
            shared_bf_maps = deconvnetlib.tools.SharedArr(smm, beamforming_maps)
            shared_source_maps = deconvnetlib.tools.SharedArr(smm, source_maps)
            shared_nn_maps = deconvnetlib.tools.SharedArr(smm, nn_maps)
            shared_CSMs = deconvnetlib.tools.SharedArr(smm, CSMs)

            fun = functools.partial(
                compare_methods,
                shared_bf_maps=shared_bf_maps,
                shared_source_maps=shared_source_maps,
                shared_nn_maps=shared_nn_maps,
                shared_CSMs=shared_CSMs,
                )

            with multiprocessing.Pool(processes=number_workers,) as pool:
                results = pool.map(func=fun,iterable=list_cases,)
        
    print('\nDone\n')

