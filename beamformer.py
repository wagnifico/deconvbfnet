#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 10 08:37:22 2021

@author: w.goncalves
"""

import numpy as np

imag = 1j # imaginary number


def conventional(P,frequency,scan_coordinates,microphone_coordinates,
                c0=343,remove_auto=True):
    """ Original sum-and-delay beamforming algorithm
    
    As presented in:
    
      Merino-Martínez, R., Sijtsma, P., Snellen, M. et al. A review of
      acoustic imaging methods using phased microphone arrays.
      CEAS Aeronaut J 10, 197–230 (2019).
      https://doi.org/10.1007/s13272-019-00383-4
    
    ARGUMENTS
    ----------
        
        P: Fourier transform of the pressure on microphones
        frequency: frequency to be analyzed, Hz
        scan_coordinates: array (N,3) with the scan coordinates,
            where N is the number of scan points
        microphone_coordinates: array (M,3) with the microphones coordinates,
            where M is the number of microphones
        c0: speed of sound, m/s
        remove_auto: remove auto-spectra (diagonal of CSM).
            Optional, default is True
        
    RETURNS
    ---------
    
        A: beamforming map on scan grid, Pa²
    
    """
    
    number_scan_points = scan_coordinates.shape[0]
    number_microphones = microphone_coordinates.shape[0]
    
    # cross-spectral matrix (CSM), Pa²
    CSM = np.matmul(P,P.conj().T)
    norm_factor = 1.0 
    # removing auto-spectra?
    if remove_auto:
        np.fill_diagonal(CSM,0.0)
        norm_factor = number_microphones / (number_microphones - 1)
    
    A = np.zeros((scan_coordinates.shape[0],1), dtype=np.complex128)
    g = np.zeros((number_scan_points,number_microphones), dtype=np.complex128)
    
    for scan_index, scan in enumerate(scan_coordinates):
        for mic_index, microphone in enumerate(microphone_coordinates):
            rs = np.sqrt( np.sum((microphone - scan)**2) )
            # time delay
            delta_t = rs/c0
            # free-field Green's function- steering vector
            g[scan_index,mic_index] = np.exp(-imag*2*np.pi*frequency*delta_t)/(4*np.pi*rs)
        
        # weighted steer vector
        wj = g[scan_index,:]/(g[scan_index,:].conj()*g[scan_index,:])
        
        # source autopower
        A[scan_index] = np.matmul(
            np.matmul(wj.conj().T,CSM), wj, 
            )
    
    # beamforming map
    # divided by M² so the signal is compatible to a single microphone
    A = (np.real(A)/(number_microphones**2))*norm_factor
    
    return A