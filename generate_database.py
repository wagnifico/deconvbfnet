#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Generating a database with source map with the sources amplitudes
and classical beamforming mapping. It also exports the CSM arrays in order
to allow a compatison with other beamforming/deconvolution methods.

Arguments:

    -n: number of cases, default is 1000
    -min: minimlal number of sources, default is 1
    -max: maximal number of sources, default is 10
    -workers: number of workers (python multiprocessing workers), default is 5
    -datafolder: destination folder, default is current working directory 
                 subfolder `database` (created if not present)
    -filename: file name
    -frequency: beamforming frequency in Hertz, default is 2000 Hz
    -grid: side discretization of square scanning grid, default is 21

Exemple:
    
    python generate_databse.py -n=500 -min=1 -max=5 -filename=data_training
    
    For generating file `data_training.npy` with 500 cases, with
    1 to 5 sources at frequency 2000 Hz, for a grid 20 x 20.

TODO: adapt to custom microphone array, custom scanning grid size,
      random amplitudes, etc...

"""

import os
import multiprocessing
import argparse
import functools
import sys

import numpy as np

sys.path.append(os.environ['BEAMLIB_LIB_FOLDER'])
import beamlib
import deconvnetlib
deconvnetlib.tools.check_version()


def calc(n_cases,number_sources,frequency,grid,signal_generator):
    """ Function to define a random source distribution and calculate
    the beamforming map.
    
    Consider fixed frequency and fixed amplitude.
    
    Since it is callled using multiprocessing, the initial state is the same.
    In order to generate random cases, random number seed must be changed.
    Using the process PID for that.
    
    ARGUMENTS
    ----------
    
        n_cases: number of input-output fields to be generated
        number_sources: tuple with min-max number of sources
        frequency: frequency of the sources, Hz
        grid: grid class instance
        signal_generator: signal class with used to generate the signals
    
    
    RETURNS
    ----------
    
        cases: list containing `n_cases` input and output maps
    
    """
    
    # using the process PID as seed for the random number generator
    process = multiprocessing.current_process()
    np.random.seed(process.pid)
    
    number_scan_points = grid.N
    scan_grid_shape = [int(np.sqrt(number_scan_points))]*2
    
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
        
        sources_pos = grid.coordinates[index_sources,:]
        
        source_map = np.zeros((number_scan_points))
        for i in index_sources:
            source_map[i] = 1.0
        source_map = source_map.reshape(scan_grid_shape)

        # coherent sources
        # signal_generator.update(sources_pos,frequencies=2000)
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
    parser.add_argument('-min',default=1,type=int)
    parser.add_argument('-max',default=10,type=int)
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
    
    
    frequency = args.frequency # frequency of source, Hz
    bf_frequency = frequency
    number_workers = args.workers
    number_cases = args.n
    
    filename = args.filename
    if filename is None:
        filename = f'data_f{frequency:05d}_n{number_cases:05d}'
    
    scan_grid_n = args.grid
    # min to max number of sources
    number_sources = [args.min, args.max]
    
    # split the cases equally among the workers
    cases_list = deconvnetlib.tools.split_cases(
        number_cases, number_workers,cumulative=False)
    
    # Defining the microphone array
    # Underbrink with 65 microphones, placed at 1.2 meters from
    # the focal plan
    array = beamlib.arrays.Underbrink(
        Na=8, Nm=8, v=5*np.pi/16, r0=0.1, rmax=0.5,
        array_center=[0,0], z=1.2, center_mic=True,
        )
    # export array in xml format
    array.export(f'{data_folder}/array.xml')
    
    # Defining the the scanning grid
    # Uniform square mesh, from -0.5 to 0.5 with 15 points on each side
    grid = beamlib.grid.Uniform(
        n=scan_grid_n,x=[-0.5,0.5],y=[-0.5,0.5],z=0.0)
    # export scanning grid in xml format
    grid.export(f'{data_folder}/grid.xml')

    method = beamlib.imaging.ConventionalBF(
        array=array,grid=grid,frequency=frequency)
    
    
    print('Generating synthetic microphone signals...\n')
    print(f'number of cases: {number_cases:d}')
    print(f'number of workers: {number_workers:d}')
    print(f'cases per worker: {cases_list}\n')
    
    # signal generator instance with a source on the center, to be 
    # update later
    # for now, using the same source and beamforming frequency
    # source_frequency = frequency
    # signal_generator = beamlib.signal.TonalMonopole(
    #     array=array,sources=[[0,0,0]],
    #     frequencies=source_frequency,c0=343,amplitudes=1.0,
    #     )
    signal_generator = beamlib.signal.UncoherentMonopole(
        array=array,sources=[[0,0,0]],
        c0=343,amplitudes=1.0,
        )
    
    # calculating the database in parallel
    calc_beam = functools.partial(
        calc,
        number_sources=number_sources,
        frequency=bf_frequency,
        signal_generator=signal_generator,
        grid=grid,
        )
    
    with multiprocessing.Pool(processes=number_workers) as pool:
        results = pool.map(func=calc_beam, iterable=cases_list,)
    
    # concatenating input (beamformed map) and output (source map)
    index_case = 0
    data = np.zeros(
        (number_cases,2,scan_grid_n,scan_grid_n),
        dtype=np.float64,
        )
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
    
    path = f'{data_folder:}/{filename}_f{frequency:05d}Hz.npy'
    print(f'\nSaving file\n {path}')
    np.save(path,data)

    path = f'{data_folder:}/{filename}_CSM_f{frequency:05d}Hz.npy'
    print(f'\nSaving file\n {path}')
    np.save(path,CSMs)
    
    print('\ndone\n')