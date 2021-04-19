#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Generating a database with source map with the sources amplitudes
and classical beamforming mapping. It also exports the CSM arrays in order
to allow a compatison with other beamforming/deconvolution methods.

"""

import os
import argparse

import deconvnetlib


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-n',default=1000,type=int)
    parser.add_argument('-min',default=1,type=int)
    parser.add_argument('-max',default=10,type=int)
    parser.add_argument('-range',default=0,type=int)
    parser.add_argument('-benchmarks',action='store_true')
    parser.add_argument('-workers',default=5,type=int)
    parser.add_argument('-datafolder',default=None,type=str)
    parser.add_argument('-filename',default=None,type=str)
    parser.add_argument('-frequency',default=2000)
    parser.add_argument('-size',default=21,type=int)
    
    args = parser.parse_args()
    
    data_folder = args.datafolder
    if data_folder is None:
        cwd = os.getcwd()
        data_folder = f'{cwd}/database/'
    os.makedirs(data_folder,exist_ok=True)
    
    frequency = int(args.frequency)
    workers = args.workers
    number_cases = args.n
    size = args.size
    
    filename = args.filename
    if filename is None:
        filename = f'data_f{frequency:05d}_n{number_cases:05d}'
    
    scan_grid_n = args.size
    # min to max number of sources
    range_number = [args.min, args.max]
    range_level = abs(args.range)
    
    generator = deconvnetlib.generator.Generator(
        database_folder=data_folder,typ='uncoherent',
        grid=None,array=None,size=size,c0=343)
    
    if not args.benchmarks:
        generator.random(
            filename=filename,
            number_cases=number_cases,
            range_number=range_number,
            range_level=range_level,
            frequency=frequency,
            workers=workers)
    else:
        grid = generator.grid
        
        for distribution in (
                deconvnetlib.benchmarks.SingleSource(),
                deconvnetlib.benchmarks.TwoSources(),
                deconvnetlib.benchmarks.TwinSources(),
                deconvnetlib.benchmarks.Circular(),
                deconvnetlib.benchmarks.Line(),
                deconvnetlib.benchmarks.RotatingLine(),
                deconvnetlib.benchmarks.ISAE()):
            
            coordinates, amplitudes = distribution.generate(grid)
            generator.fixed(
                filename=f'benchmarks_{distribution.name}',
                coordinates=coordinates,
                amplitudes=amplitudes,
                frequency=frequency,
                workers=workers)
    