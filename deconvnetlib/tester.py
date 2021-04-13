#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Script for comparing model with classical deconvolution methods
It uses Beamlib implementations of the deconvolution methods

"""

import os
import sys
import argparse
import functools
import multiprocessing
import multiprocessing.managers

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.environ['BEAMLIB_LIB_FOLDER'])
import beamlib
beamlib.check_version()
import deconvnetlib


class Tester():
    
    def __init__(self,parameters,experiment_folder=None,
             database_folder=None,database_format=None):
        
        # doing calculation in GPU if available
        gpus = 0
        if torch.cuda.is_available(): gpus += 1
    
        if database_folder is None: database_folder = './database/'
        if database_format is None: database_format = '{:}.npy'
        
        self.model, self.parameters, self.folders = deconvnetlib.loader.load_model(
            experiment_folder,parameters,
            checkpoint_file=None,verbose=True)
        
        self.database_folder = database_folder
        self.database_format = database_format
        self.experiment_folder = self.folders['exp']
    

        
    def test(self,case_name):
        
        filename = f'{self.database_folder:}/' + self.database_format.format(case_name)
        losses, count_target, count_estimation, ratios = evaluate_model(
            self.model,filename,plot=True)

        result_file = f'{self.experiment_folder}/test.{case_name}.csv'
        with open(result_file,'w') as f:
            f.write('{:>5},{:>12},{:>8},{:>8},{:>8}\n'.format(
                '#','loss','target','output','ratio')
            )
            for ind, (loss, tar, est, ratio) in enumerate(
                zip(losses, count_target, count_estimation, ratios)
            ):
                f.write(
                    f'{ind:05d},{loss:12.4e},{int(tar):8d},'
                    f'{int(est):8d},{ratio:8.2f}\n'
                    )
        
        with open(result_file,'r') as f:
            print(f.read())
            print('\n')
        
        
    def compare():
        pass
        
        
def evaluate_model(model,data,name=None,plot=True,epsilon=1e-1):
    """ Evaluating the model for a given database
    
    ARGUMENTS
    ----------

        data: a numpy array with a set of inputs and outputs, format , or 
            a path to numpy file (*.npy) with the data.

        name: string with the name to be used when saving the files. Optional,
            default is `None`, considers either the filename if `data` is
            a path and `test` otherwise.

        plot: boolean defining to plot the comparisons. Optional, default
            is `True`.

        epsilon: threshold for defining a point in a map as a source. Used to
            compare the number of expected and estimated sources. Optional,
            default is 0.01 .
        
    RETURNS
    ----------

        losses: tensor with the loss for each item of the batch.
        
        count_target: tensor with the number of sources in the target map.

        count_estimation: tensor with the number of sources in the
            deconvoluted map.

        ratios: tensor with ratio between the target and estimated number
            of sources.

    """

    # extracting the casename from the filename
    data_set = deconvnetlib.dataset.DeconvNetDataset(data)

    if name is None:
        if type(data) is str:
            name = data.split('/')[-1].replace('.npy','')
        else:
            name = 'test'
    print(f'\nEvaluating: {name:} ...\n')
    
    result_file_format = 'result_' + name + '_{:06d}'

    # considering big batch such as to get all cases
    data_loader = torch.utils.data.DataLoader(
        data_set,num_workers=4,batch_size=500)

    for batch in data_loader:
        x, y = batch
        y_hat = model.net(x)

        # calculating the loss for every individual case
        losses = torch.zeros(x.shape[0])
        count_target = losses.clone()
        count_estimation = losses.clone()

        for i, (target, estimation) in enumerate(zip(y,y_hat)):
            losses[i] = model.loss(
                estimation.unsqueeze(0), target.unsqueeze(0)
            )
            # ratio between the number of estimated sources and the number
            # of effective number of sources in the target map
            count_target[i] = int(torch.sum(target > epsilon))
            count_estimation[i] = int(torch.sum(estimation > epsilon))
            
        # generating a figure with the source map (target), beamforming
        # map (input) and deconvoluted map (output)
        if plot:
            fig, ax = deconvnetlib.visualize.plot_evaluation(
                x, y, y_hat,
                filename=model.hparams["results_folder"]+'/'+result_file_format)
    
    ratios = count_estimation/count_target
    
    print('\nDone\n')

    return losses, count_target, count_estimation, ratios


def compare_methods(
    indexes,
    beamforming_args,
    shared_bf_maps,shared_source_maps,
    shared_nn_maps,shared_CSMs,
    filename_format,loss_function):
    """ Function for comparing classical deconvolution methods and NN
    
    It produces images with the classical beamforming map, the DAMAS and
    CLEAN-SC maps and the NN output map. To call it, SharedArr instances of 
    database and NN results are necessary

    """

    threshold = -15
    colorbar_ticks = [-15,-10,-5,0]
    current_proc = multiprocessing.current_process()
    
    #beamforming_maps = shared_bf_maps.read() # recalculating the beamforming map
    source_maps = shared_source_maps.read()
    nn_maps = shared_nn_maps.read()
    CSMs = shared_CSMs.read()
    
    scan_grid_n = source_maps.shape[-1]
    grid_points = scan_grid_n*scan_grid_n
    
    calc_loss = lambda est, target: model.loss(
        torch.tensor(est).unsqueeze(0), torch.tensor(target).unsqueeze(0) )
    
    
    fig, axs = plt.subplots(
        nrows=1,ncols=4,figsize=(17.5/2.54,4.5/2.4),
        sharex=True,sharey=True,
        constrained_layout=True
        )

    counter = 0
    for case_ind in indexes:

        source_map = source_maps[case_ind,:,:]
        source_map_list = source_map.reshape((grid_points,1))
        nn_map = nn_maps[case_ind,0,:,:]
        CSM = CSMs[case_ind]

        
        # selecting the sources location based on the map and the grid
        list_positions = np.arange(np.size(source_map_list))
        list_positions = np.expand_dims(list_positions,-1)

        sources_index = list_positions[source_map_list > 0]
        sources = np.array(
            [grid.coordinates[s,:] for s in sources_index])

        ax = axs[-1]
        nn_loss = calc_loss(nn_map/np.max(nn_map),source_map)
        loss_string = deconvnetlib.visualize.fancy_scientific(f'{nn_loss:.2e}')
        ax.set_xlabel(rf'MSE = {loss_string}',fontsize=8,)
        
        if counter == 0:
            # convert to dB
            nn_map_level = beamlib.imaging.calculate_level(nn_map)
            _, _, image_CNN = beamlib.visualize.surface.plot_grid(
                grid.x,grid.y,nn_map_level,ax=ax)
            cbar = beamlib.visualize.surface.add_colorbar(
                fig, image_CNN,
                label=r'$\Delta$ source power, dB',
                ax=ax, shrink=0.6, fraction=0.025, aspect=30)
            cbar.ax.yaxis.set_tick_params(pad=1)
            cbar.set_ticks(colorbar_ticks)
            cbar.ax.tick_params(length=2.0,width=0.5)
            
            # defining the colomap/colorbar limits
            image_CNN.set_clim([threshold,0])
            sources_CNN = ax.plot(
                sources[:,0],sources[:,1],'xg',
                linewidth=0.5,markersize=2.5)[0]
            ax.set_title('CNN', size=8)
            ax.set_xticks([]), ax.set_yticks([])

            # list to store the classical deconvolution methods images
            # and sources plots
            image_convs, sources_convs = [], []
        else:
            image_CNN.set_data(beamlib.imaging.calculate_level(nn_map))
            sources_CNN.set_data(sources[:,0],sources[:,1])

        method_ind = 0
        for method, ax in zip(
                [beamlib.imaging.ConventionalBF(**beamforming_args),
                beamlib.imaging.DAMAS(**beamforming_args),
                beamlib.imaging.CLEAN_SC(**beamforming_args),
                ],
                axs[:-1]
            ):
            
            # performing the beamforming calculation
            method.solve(CSM)
            
            # calculating the loss
            method_map = method.A/np.max(method.A)
            method_map = np.abs(method_map.reshape((scan_grid_n,scan_grid_n)))
            method_loss = calc_loss(method_map,source_map)
            loss_string = deconvnetlib.visualize.fancy_scientific(f'{method_loss:.2e}')
            ax.set_xlabel(rf'MSE = {loss_string}',fontsize=8,)
        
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
                mappable.set_clim([threshold,0])
                
                ax.set_title(method.name, size=8)
                ax.set_xticks([]), ax.set_yticks([])
            else:
                image_convs[method_ind].set_data(
                    method.level.reshape(scan_grid_n,scan_grid_n))
                sources_convs[method_ind].set_data(
                    sources[:,0],sources[:,1])
                method_ind += 1

        figure_filename = filename_format.format(case_ind)

        print(f'{current_proc._identity[0]} - {figure_filename}')
        fig.savefig(figure_filename, dpi=400, transparent=True)

        counter += 1


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-parameters',default=None)
    parser.add_argument('-experiment_folder',default=None)
    parser.add_argument('-database_folder',default=None)
    parser.add_argument('-database_format',default=None)
    parser.add_argument('-array',default=None)
    parser.add_argument('-grid',default=None)
    parser.add_argument('-num_workers',default=10,type=int)

    args = parser.parse_args()

    # loading the neural network and loading the optimized weights
    model, parameters, folders = deconvnetlib.loader.load_model(
        args.experiment_folder,args.parameters,
        checkpoint_file=None,verbose=True)

    database_folder = args.database_folder
    if database_folder is None: database_folder = os.getcwd() + '/database/'
    database_format = args.database_format
    if database_format is None: database_format = '{:}.npy'

    number_workers = args.num_workers
    
    # Load the microphone array
    array = args.array
    if array is None: array = database_folder + '/array.xml'
    array = beamlib.arrays.ArrayBase(array)

    # Load the scanning grid
    grid = args.grid
    if grid is None: grid = database_folder + '/grid.xml'
    grid = beamlib.grid.GridBase(grid)
    
    beamforming_args = dict(array=array,grid=grid,frequency=2000)
    
    # loop for several deconvolution techniques
    for case_name in ('benchmarks','random'):
        database = np.load(
            f'{database_folder:}/' + database_format.format(case_name))
        CSMs = np.load(
            f'{database_folder:}/' + database_format.format(case_name + '_CSM'))

        beamforming_maps = database[:,0,:,:]
        source_maps = database[:,1,:,:]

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
        print('cases distribution:')
        for index_worker, cases in enumerate(list_cases):
            print(f'\t{index_worker}: {cases}')
        print('\n')

        results_path = folders['results']
        filename_format = \
            f'{results_path:}/comparison_{case_name:}_' + r'{:06d}.png'

        with multiprocessing.managers.SharedMemoryManager() as smm:
            # sharing variables
            shared_bf_maps = deconvnetlib.tools.SharedArr(smm, beamforming_maps)
            shared_source_maps = deconvnetlib.tools.SharedArr(smm, source_maps)
            shared_nn_maps = deconvnetlib.tools.SharedArr(smm, nn_maps)
            shared_CSMs = deconvnetlib.tools.SharedArr(smm, CSMs)

            fun = functools.partial(
                compare_methods,
                beamforming_args=beamforming_args,
                shared_bf_maps=shared_bf_maps,
                shared_source_maps=shared_source_maps,
                shared_nn_maps=shared_nn_maps,
                shared_CSMs=shared_CSMs,
                filename_format=filename_format,
                loss_function=model.loss,
                )

            with multiprocessing.Pool(processes=number_workers,) as pool:
                results = pool.map(func=fun,iterable=list_cases,)
        
    print('\nDone\n')

