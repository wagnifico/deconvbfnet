#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  9 08:23:20 2021

@author: w.goncalves

Generating a database with source map and classical beamforming mapping

"""

import os

import numpy as np
import generator
import beamformer

if __name__ == '__main__':
    print('Generating synthetic microphone signals...')

    cwd = os.getcwd()
    data_folder = f'{cwd}/database/'
    
    # scanning grid
    # uniform square grid
    scan_grid_n = 20
    scan_grid_shape = [scan_grid_n,scan_grid_n]
    number_scan_points = scan_grid_n*scan_grid_n
    scan_x = np.linspace(-0.5,0.5,num=scan_grid_n)
    scan_y = scan_x.copy()
    
    scan_X, scan_Y = np.meshgrid(scan_x,scan_y)
    scan_Z = scan_X.copy()*0 + 0.0
    
    # flatten coordinates
    scan_coordinates = np.vstack(
        [arr.reshape(number_scan_points) for arr in (scan_X,scan_Y,scan_Z)]
        ).T
    
    antenna = generator.MicrophoneArray()
    microphones, number_microphones = antenna.underbrink(z=1.2)
    
    
    # min to max number of sources
    number_sources = [1, 10]
    
    
    number_cases = 500
    data = np.zeros(
        (number_cases,2,scan_grid_n,scan_grid_n),dtype=np.float64)
    
    f = 2000 # frequency of source, Hz
    
    def calc():
        """ Function to define the random source distribution and calculate
        the beamforming map.
        
        Fixed frequency and fixed amplitude
        """
        
        # number of sources following an uniform distribution
        n_sources =  np.random.randint(
            low=number_sources[0],high=number_sources[1]+1)
        # selecting points using uniform distribution, no replacement
        index_sources = np.random.choice(
            number_scan_points, size=n_sources, replace=False)
        
        sources_pos = scan_coordinates[index_sources,:]
        
        source_map = np.zeros((number_scan_points))
        for i in index_sources:
            source_map[i] = 1.0
        source_map = source_map.reshape(scan_grid_shape)
        
        signal_generator = generator.SignalGenerator(
            microphones=microphones,
            sources=sources_pos,
            frequencies=[f],
            c0=343,
            amplitudes=1.0
            )
        
        beam_map = beamformer.conventional(
            signal_generator.signal,f,
            scan_coordinates,microphones,
            ).reshape(scan_grid_shape)
        
        return beam_map, source_map
    
    
    
    for n in range(number_cases):
    
        beam_map, source_map = calc()
        
        # in order to flatten the design space, normalizing the beamforming map
        # doing this inside the convolution code!?
        # beam_norm = (beam_map - np.mean(beam_map))/np.std(beam_map)
        
        # concatenating input (beamformed map) and output (source map)
        data[n,0,:,:] = beam_map
        data[n,1,:,:] = source_map
    
    
        # plotting the input and output fields
        # 
        
        # fig, ax, source_mesh = generator.plot_grid(
        #     scan_X,scan_Y,source_map.reshape(scan_grid_shape)
        #     )
        # cbar = fig.colorbar(source_mesh, shrink=0.8,)
        # cbar.ax.tick_params(labelsize=6)
        # cbar.set_label(r'$\Delta$ source power, dB', size=7)
        
        
        # beam_max = np.max(beam_map)
        # fig, ax, beam_mesh = generator.plot_grid(
        #     scan_X,scan_Y,
        #     10*np.log10(beam_map.reshape(scan_grid_shape)/beam_max)
        #     )
        # cbar = fig.colorbar(beam_mesh, shrink=0.8,)
        # cbar.ax.tick_params(labelsize=6)
        # cbar.set_label(r'$\Delta$ source power, dB', size=7)
        
        
        # beam_norm = beam_map.copy()
        # # beam_norm[beam_norm < 0] = 0
        
        # fig, ax, beam_mesh = generator.plot_grid(
        #         scan_X,scan_Y,
        #         beam_norm.reshape((scan_grid_n,scan_grid_n))
        #         )
        # cbar = fig.colorbar(beam_mesh, shrink=0.8,)
        # cbar.ax.tick_params(labelsize=6)
        # cbar.set_label(r'$\Delta$ source power, dB', size=7)
        
        
        if n % 10 == 0:
            print(f'{n:05d}/{number_cases:05d}')


    filename = f'{data_folder:}/data_f{f:05d}_n{number_cases:05d}.npy'
    np.save(filename,data)
    
    
    print('done')