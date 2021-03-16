#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Generating a database with source map with the sources amplitudes
and classical beamforming mapping

Arguments:

    -n: number of cases, default is 1000
    -min: minimlal number of sources, default is 1
    -max: maximal number of sources, default is 10
    -workers: number of workers (python multiprocessing workers), default is 5
    -datafolder: destination folder, default is current working directory 
                 subfolder `database` (created if not present)
    -filename: file name
    -frequency: signal frequency in Hertz, default is 2000 Hz
    -grid: side discretization of square scanning grid, default is 20

Exemple:
    
    python generate_databse.py -n=500 -min=1 -max=5 -filename=data_training
    
    For generating file `data_training.npy` with 500 cases, with
    1 to 5 sources at frequency 200 Hz, for a grid 20 x 20.

TODO: adapt to custom microphone array, custom scanning grid size,
      random amplitudes, etc...

"""

import os
import multiprocessing
import argparse
import functools

import numpy as np

import generator
import beamformer


def calc(n_cases,number_sources,frequency,amplitude):
    """ Function to define a random source distribution and calculate
    the beamforming map.
    
    Consider fixed frequency and fixed amplitude, sinusoidal ponctual
    monopoles (coherent)
    
    Since it is callled using multiprocessing, the initial state is the same.
    In order to generate random cases, random number seed must be changed.
    Using the process PID for that.
    
    
    ARGUMENTS
    ----------
    
        n_cases: number of input-output fields to be generated
        number_sources: tuple with min-max number of sources
        frequency: frequency of the sources, Hz
        amplitude: amplitude of the sources
    
    
    RETURNS
    ----------
    
        cases: list containing `n_cases` input and output maps
    
    """
    
    # using the process PID as seed for the random number generator
    process = multiprocessing.current_process()
    np.random.seed(process.pid)
        
    worker_number = \
        int(multiprocessing.current_process().name.split('-')[-1])
    cases = []
    
    for index_case in range(n_cases):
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
            frequencies=[frequency],
            c0=343,
            amplitudes=amplitude,
            )
        
        beam_map = beamformer.conventional(
            signal_generator.signal,frequency,
            scan_coordinates,microphones,
            ).reshape(scan_grid_shape)
    
        if index_case % 10 == 0:
            print(f'{worker_number:d} - {index_case:05d}/{n_cases:05d}')
        
        cases.append((beam_map, source_map))
    
    return cases


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-n',default=1000,type=int)
    parser.add_argument('-min',default=1,type=int)
    parser.add_argument('-max',default=10,type=int)
    parser.add_argument('-workers',default=5,type=int)
    parser.add_argument('-datafolder',default=None,type=str)
    parser.add_argument('-filename',default=None,type=str)
    parser.add_argument('-frequency',default=2000)
    parser.add_argument('-grid',default=20,type=int)
    
    args = parser.parse_args()
    
    data_folder = args.datafolder
    if data_folder is None:
        cwd = os.getcwd()
        data_folder = f'{cwd}/database/'
    os.makedirs(data_folder,exist_ok=True)
    
    
    frequency = args.frequency # frequency of source, Hz
    number_workers = args.workers
    number_cases = args.n
    
    filename = args.filename
    if filename is None:
        filename = f'data_f{frequency:05d}_n{number_cases:05d}'
    
    scan_grid_n = args.grid
    # min to max number of sources
    number_sources = [args.min, args.max]
    
    # scanning grid
    # uniform square grid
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
    
    # split the cases equally among the workers
    cases_per_worker = number_cases // number_workers
    cases_list = [cases_per_worker for i in range(number_workers)]
    index_to_add = 0
    while sum(cases_list) < number_cases:
        if index_to_add > len(cases_list) - 1:
            index_to_add = 0
        else:
            index_to_add += 1
        cases_list[index_to_add] += 1
    
    data = np.zeros(
        (number_cases,2,scan_grid_n,scan_grid_n),dtype=np.float64)
    
    
    
    print('Generating synthetic microphone signals...\n')
    print(f'number of cases: {number_cases:d}')
    print(f'number of workers: {number_workers:d}')
    print(f'cases per worker: {cases_list}\n')
    
    # calculating the database in parallel
    calc_beam = functools.partial(
        calc, number_sources=number_sources, frequency=frequency,
        amplitude=1.0)
    
    with multiprocessing.Pool(processes=number_workers) as pool:
        results = pool.map(func=calc_beam, iterable=cases_list,)
    
    # concatenating input (beamformed map) and output (source map)
    index_case = 0
    for result in results:
        for (beam_map, source_map) in result:
            data[index_case,0,:,:] = beam_map
            data[index_case,1,:,:] = source_map
            
            index_case += 1
    
    filename = f'{data_folder:}/{filename}.npy'
    print(f'\nSaving file\n {filename}')
    np.save(filename,data)
    
    print('\ndone\n')