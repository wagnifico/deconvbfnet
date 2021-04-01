#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Generating a database with source map with the sources amplitudes
and classical beamforming mapping

Arguments:

    -workers: number of workers (python multiprocessing workers), default is 5
    -datafolder: destination folder, default is current working directory 
                 subfolder `database` (created if not present)
    -filename: file name
    -frequency: beamforming frequency in Hertz, default is 2000 Hz
    -grid: side discretization of square scanning grid, default is 21


TODO: merge this with generate_database.py

"""

import os
import multiprocessing
import argparse
import functools
import sys

import numpy as np

sys.path.append(os.environ['BEAMLIB_LIB_FOLDER'])
import beamlib

def calc(sources,frequency,grid,signal_generator):
    """ Function to define a random source distribution and calculate
    the beamforming map.
    
    Consider fixed frequency and fixed amplitude.
    
    Since it is callled using multiprocessing, the initial state is the same.
    In order to generate random cases, random number seed must be changed.
    Using the process PID for that.
    
    ARGUMENTS
    ----------
    
        sources: list with the sources coordinates for each case
        frequency: frequency of the beamforming, Hz
        grid: grid class instance
        signal_generator: signal class with used to generate the signals
    
    
    RETURNS
    ----------
    
        cases: list containing the input and output maps
    
    """
    
    # using the process PID as seed for the random number generator
    process = multiprocessing.current_process()
    np.random.seed(process.pid)
    
    number_scan_points = grid.N
    scan_grid_shape = [int(np.sqrt(number_scan_points))]*2
    
    worker_number = \
        int(multiprocessing.current_process().name.split('-')[-1])
    n_cases = len(sources)
    cases = []
    
    for index_case in range(n_cases):
        sources_pos = sources[index_case]
        source_map = np.zeros((number_scan_points))
        for pos in sources_pos:
            index_source = np.argwhere((grid.coordinates == pos).all(axis=1))
            
            source_map[index_source] = 1.0
        source_map = source_map.reshape(scan_grid_shape)

        # coherent sources
        signal_generator.update(sources_pos)
        # calculate cross-spectral matrix (CSM)
        signal_generator.calc_CSM(frequency=frequency,nfft=1024)
        
        # performing the beamforming calculation
        beam_map = method.solve(signal_generator.CSM)
        beam_map = np.abs(beam_map).reshape(scan_grid_n,scan_grid_n)
    
        if index_case % 10 == 0:
            print(f'{worker_number:d} - {index_case:05d}/{n_cases:05d}')
        
        cases.append((beam_map, source_map, signal_generator.CSM))
    
    return cases


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-n',default=1000,type=int)
    parser.add_argument('-workers',default=5,type=int)
    parser.add_argument('-datafolder',default=None,type=str)
    parser.add_argument('-filename',default=None,type=str)
    parser.add_argument('-frequency',default=2000)
    parser.add_argument('-grid',default=21,type=int)
    
    args = parser.parse_args()
    
    data_folder = args.datafolder
    if data_folder is None:
        cwd = os.getcwd()
        data_folder = f'{cwd}/database/'
    os.makedirs(data_folder,exist_ok=True)
    
    
    frequency = args.frequency # frequency of beamforming, Hz
    bf_frequency = frequency
    number_workers = args.workers
    number_cases = args.n
    
    filename = args.filename
    if filename is None:
        filename = f'data_f{frequency:05d}_n{number_cases:05d}'
    
    scan_grid_n = args.grid
    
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
    
    method = beamlib.imaging.ConventionalBF(
        array=array,grid=grid,frequency=frequency)


    sources = []

    # 1 - single source moving from center to edge
    center_index = scan_grid_n // 2
    for delta_x in range(scan_grid_n-center_index):
        sources.append(
            np.array([
                [grid.x[center_index + delta_x],grid.y[center_index],0.0]
            ])
        )
    # 2 - single source at the center with another source moving to border
    for delta_x in range(1,scan_grid_n-center_index):
        sources.append(
            np.array([
                [grid.x[center_index],grid.y[center_index],0.0],
                [grid.x[center_index+delta_x],grid.y[center_index],0.0]
            ])
        )
    # 3 - two sources moving to border
    distance_points = 2
    for delta_x in range(1,scan_grid_n-center_index-distance_points):
        sources.append(
            np.array([
                [grid.x[center_index+delta_x],grid.y[center_index],0.0],
                [grid.x[center_index+delta_x+distance_points],grid.y[center_index],0.0]
            ])
        )

    
    # split the cases equally among the workers
    number_cases = len(sources)
    cases_per_worker = number_cases // number_workers
    cases_list = [cases_per_worker for i in range(number_workers)]
    index_to_add = 0
    while sum(cases_list) < number_cases:
        if index_to_add > len(cases_list) - 1:
            index_to_add = 0
        else:
            index_to_add += 1
        cases_list[index_to_add] += 1
    # selecting the corresponding list of sources to be given to each worker
    sources_list = []
    counter_cases = 0
    for cases_per_worker in cases_list:
        sources_list.append(
            sources[counter_cases:counter_cases+cases_per_worker])
        counter_cases += cases_per_worker
    
    print('Generating synthetic microphone signals...\n')
    print(f'number of cases: {number_cases:d}')
    print(f'number of workers: {number_workers:d}')
    print(f'cases per worker: {cases_list}\n')
    
    # signal generator instance with a source on the center, to be 
    # update later
    signal_generator = beamlib.signal.UncoherentMonopole(
        array=array,sources=[[0,0,0]],
        c0=343,amplitudes=1.0,
        )
    
    # calculating the database in parallel
    calc_beam = functools.partial(
        calc,
        frequency=bf_frequency,
        signal_generator=signal_generator,
        grid=grid,
        )

    with multiprocessing.Pool(processes=number_workers) as pool:
        results = pool.map(func=calc_beam, iterable=sources_list,)
    
    # concatenating input (beamformed map) and output (source map)
    index_case = 0
    data = np.zeros(
        (number_cases,2,scan_grid_n,scan_grid_n),dtype=np.float64)
    CSMs = np.zeros(
        (number_cases,array.number_microphones,array.number_microphones),
        dtype=np.complex128,
        )
    for result in results:
        for beam_map, source_map, CSM in result:
            data[index_case,0,:,:] = beam_map
            data[index_case,1,:,:] = source_map
            CSMs[index_case,:,:] = CSM
            
            index_case += 1
        
    path = f'{data_folder:}/{filename}.npy'
    print(f'\nSaving file\n {path}')
    np.save(path,data)

    path = f'{data_folder:}/{filename}_CSM.npy'
    print(f'\nSaving file\n {path}')
    np.save(path,CSMs)
    
    print('\ndone\n')