#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Testing script

"""

import argparse

import deconvnetlib
deconvnetlib.check_version()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-parameters',default=None)
    parser.add_argument('-experiment_folder',default=None)
    parser.add_argument('-database_folder',default=None)
    parser.add_argument('-database_format',default=None)
    parser.add_argument('-case_name',default=None)
    parser.add_argument('-array',default=None)
    parser.add_argument('-grid',default=None)
    parser.add_argument('-workers',default=10,type=int)

    args = parser.parse_args()

    database_folder = args.database_folder
    if database_folder is None: database_folder = './database/'
    database_format = args.database_format
    if database_format is None: database_format = '{:}.npz'
    case_name = args.case_name
    if case_name is None: case_name = 'testing'

    tester = deconvnetlib.tester.Tester(
        args.parameters,args.experiment_folder,database_folder,database_format)
    
    # testing - comparison of target and estimation pairs
    tester.test(case_name)
    
    workers = args.workers
    array = args.array
    grid = args.grid
    
    # comparing - evaluating CNN versus canonical deconvolution methods
    tester.compare(case_name,array=array,grid=grid,workers=workers)
    