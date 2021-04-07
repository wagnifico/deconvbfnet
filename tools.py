#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Functions for plotting the results

"""


import multiprocessing

import multiprocessing.shared_memory
import multiprocessing.managers


import numpy as np


def create_shared_array(smm,arr):
    """ Create a shared array for a given SharedMemoryManager
    
    For creating the manager:
        
        '''
        with multiprocessing.managers.SharedMemoryManager() as smm:
            [code here]
        '''
    
    ARGUMENTS
    ----------
    
        smm: SharedMemoryManager instance where the shared memory blocks
            will be initiated
            
        arr: numpy array to be shared
    
    RETURNS
    ----------
    
        (arr_shm, shape_sl, arr.dtype): tuple with all the variables
            necessary to reach the shared array:
            - arr_shm: SharedMemory instance with the 1D data
            - shape_sl: ShareableList with the original shape of array
            - arr.dtype: type of the data, used for reading
    
    """
    shape = arr.shape
    if type(shape) is not tuple:
        shape = shape.tolist()
    
    shape_sl = smm.ShareableList(shape)
    
    arr_shm = smm.SharedMemory(size=arr.nbytes)
    buffered_arr = np.ndarray(
        arr.size, dtype=arr.dtype, buffer=arr_shm.buf)
    # copy the original data into shared memory
    buffered_arr[:] = arr[:].reshape(arr.size)
    
    return arr_shm, shape_sl, arr.dtype


def read_shared_array(arr_shm,shape_sl,dtype):
    """ Recover a shared array for a given SharedMemory and ShareableList
    
    Must be called within the shared memory manager. Arguments are as
    returned by `create_shared_array`
    
    ARGUMENTS
    ----------
    
        arr_shm: SharedMemory instance with the 1D data
        shape_sl: ShareableList with the original shape of array
        dtype: type of the data
        
    RETURNS
    ----------
    
        arr: numpy array
    
    """
    shape = list(shape_sl)
    arr = np.ndarray((np.prod(shape)), dtype=dtype, buffer=arr_shm.buf)
    arr = arr.reshape(shape)
    
    return arr