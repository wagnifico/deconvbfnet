#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 12 07:42:20 2021

@author: w.goncalves

Classes and script to generate a synthetic signal for microphones in an 
array orthogonal to the scan grid.

Default parameters reproduce the cases plotted in Xu et al. 2021

"""

import numpy as np

import matplotlib
matplotlib.use('Agg') # backend only
import matplotlib.pyplot as plt

class MicrophoneArray():
    """ Defining array of microphones
    """
    def __init__(self,):
        
        
        self.plot_pros = dict(
            marker='.',
            linestyle='',
            color='b',
            markerfacecolor='none',
            )
            
        pass


    def __call__(self,array_name,**k_wargs):
        pass


    def rectangular_grid(self,
                         array_side=1.0,n_grid=10,
                         array_center=[0,0],z=1.0,):
        """
        
        Rectangular grid
        
        ARGUMENTS
        ----------
        
            array_side: size of the array in meter, 1.0 m as default
                        If a single value, a square array will be generated,
                        Use a list to define non-square array [Lx,Ly]
            n_grid: grid discretization in each direction, 10 as default.
                    If a single value, uniform discretization will be used,
                    use a list to define non-uniform discretization [nx,ny]
            array_center: coordinates of the center of the array in meters,
                          [0, 0] as default
            z: z coordinate of the array (in meters), 1.0 as default
        
        RETURNS
        ----------
        
            microphones: column array with the microphones coordinates
                         [x,y,z] in meters
            number_microphones: number of microphones
        
        """
        
        if not isinstance(n_grid,list):
            n_grid = [n_grid,n_grid]
            
        if not isinstance(array_side,list):
            array_side = [array_side,array_side]
        
        half_side = [L/2 for L in array_side]
        
        number_microphones = n_grid[0]*n_grid[1]
        mic_x = np.linspace(
            array_center[0] - half_side[0],
            array_center[0] + half_side[0],
            num=n_grid[0]
            )
        mic_y = np.linspace(
            array_center[1] - half_side[1],
            array_center[1] + half_side[1],
            num=n_grid[1]
            )
        
        mic_X, mic_Y = np.meshgrid(mic_x,mic_y)
        mic_Z = mic_X.copy()*0 + z
        
        # flatten coordinates
        microphones = np.vstack(
            [arr.reshape(number_microphones) for 
                 arr in (mic_X,mic_Y,mic_Z)]
            ).T
            
        self.name = 'rectangular-grid'
        self.microphones = microphones
        
        return microphones, number_microphones



    def underbrink(self,
                   Na=8, Nm=8, v=5*np.pi/16, r0=0.1, rmax=0.5,
                   array_center=[0,0],z=1.0,center_mic=True):
        """
        
        Underbrink array - from Zibber 2013
        Planar!
        Default values return an array with 65 microphones
        
        ARGUMENTS
        ----------
            
            Na: number of spirals
            Nm: number of microphones per spiral
            v: spiral angle, rad
            r0: starting radius in meters, 0.1 m as default 
            rmax: final radius in meters, 0.5 m as default
            array_center: coordinates of the center of the array in meters,
                          [0, 0] as default
            z: z coordinate of the array (in meters), 1.0 as default
            center_mic: boolean to define to add a central microphone,
                        True as default
        
        RETURNS
        ----------
        
            microphones: column array with the microphones coordinates
                         [x,y,z] in meters
            number_microphones: number of microphones
        
        """
        
        v_cot = np.arctan(v)
        r = np.zeros((Na,Nm))
        number_microphones = r.size
        
        theta = r.copy()
        r[:,0] = r0
        for m in range(1,Na+1):
            for n in range(1,Nm+1):
                if n > 1:
                    r[m-1,n-1] = np.sqrt( (2*n - 3) / (2*Nm - 3) )*rmax
                
                theta[m-1,n-1] = np.log(r[m-1,n-1]/r0)/v_cot + (m - 1)*2*np.pi/Na
                
        r = r.reshape(number_microphones)
        theta = theta.reshape(number_microphones)
        
        mic_x = r*np.cos(theta)- array_center[0]
        mic_y = r*np.sin(theta) - array_center[1]
        mic_z = mic_x.copy()*0 + z
        
        microphones = np.vstack((mic_x,mic_y,mic_z)).T
        # adding mic on the center
        if center_mic:
            number_microphones += 1
            microphones = np.vstack(
                ([*array_center,z], microphones),
                )
        
        self.name = 'underbrink'
        self.microphones = microphones
        
        return microphones, number_microphones


    def plot(self,ax=None):
        """ Plot the microphone array on a given axis """
        
        if ax is None: ax = plt.gca()
        
        microphones_artist = ax.plot(
            self.microphones[:,0],
            self.microphones[:,1],
            **self.plot_pros,
        )
        
        return microphones_artist
        
        

class SignalGenerator():
    
    """
    
    ARGUMENTS
    ----------
    
        microphones: column array with the position of the microphones. 
                     Coordinates in meters, 3 dimensional (x,y,z)
        sources: column array with the position of the sources to be simulated.
                 Coordinates in meters, 3 dimensional (x,y,z)
        frequencies: list of frequencies (in Hz) to be modeled
        c0: speed of sound in m/s. Optional, 343 m/s as default
        amplitudes: list/scalar with the amplitude of the sources. if scalar
                    all sources wil have the same amplitude
                    Optional, 1.0 as default (same amplitude for all)
    
    RETURNS
    ----------
    
        ##none##
    
    """
    
    def __init__(self, microphones, sources, frequencies,
                 c0=343, amplitudes=1.0):
        
        c0 = 343 # sound spped, m/s
        imag = 1j # imaginary number
    
        self.microphones = microphones
        self.sources = sources 
        self.frequencies = frequencies
    
        self.number_frequencies = len(frequencies)
        self.number_microphones = len(microphones)
        self.number_sources = len(sources)
        
        # microphones spectral pressure
        signal = np.zeros(
            (self.number_microphones,self.number_frequencies),
            dtype=np.complex128
            )
        
        if type(amplitudes) is not list:
            amplitudes = [amplitudes]*len(sources)
        
        # generating the sources signal (spectral)
        # spherical (monopole) in-phase and uncorrelated sources
        for s_index, source in enumerate(np.array(sources)):
            for mic_index, microphone in enumerate(microphones):
                for freq_index, frequency in enumerate(frequencies):
                    rs = np.sqrt(
                        np.sum((source - microphone)**2)
                    )
                    # time delay
                    delta_t = rs/c0
                    # monopole source spectra
                    source_pressure = amplitudes[s_index]*np.exp(
                        -imag*2*np.pi*frequency*delta_t)/(4*np.pi*rs)
                    
                    signal[mic_index,freq_index] += source_pressure
                
        self.signal = signal
        
    def __call__(self,):
        return self.signal
    
    
    def export(self, filename):
        # exporting data
        np.savez(
            filename,
            coordinates=self.microphones,
            sources=self.sources,
            number_microphones=self.number_microphones,
            number_sources=self.number_sources,
            signal=self.signal,
        )
        


if __name__ == '__main__':
    print('Generating synthetic microphone signals...')
    data_folder = './data/'
    
    # scanning grid
    # uniform square grid
    scan_grid_n = 15
    number_scan_points = scan_grid_n*scan_grid_n
    scan_x = np.linspace(-0.5,0.5,num=scan_grid_n)
    scan_y = scan_x.copy()
    
    scan_X, scan_Y = np.meshgrid(scan_x,scan_y)
    scan_Z = scan_X.copy()*0 + 0.0  
    
    # flatten coordinates
    scan_coordinates = np.vstack(
        [arr.reshape(number_scan_points) for arr in (scan_X,scan_Y,scan_Z)]
        ).T
    
    microphone_array = MicrophoneArray()
    microphones, number_microphones =  microphone_array.underbrink()
    
    
    for f in [800,2000]: # frequency of source, Hz
        # reproducing the example by XU 2021 - Figure 12
        sources_pos = [[ scan_x[0], scan_y[-1],  .0],
                       [ scan_x[4],  scan_y[0],  .0],
                       [ scan_x[7],  scan_y[0],  .0],
                       [ scan_x[9],  scan_y[3],  .0],
                       [scan_x[-2],  scan_y[2],  .0],
                       [scan_x[-1],  scan_y[1],  .0]]
        sources_pos = np.array(sources_pos)
        signal_generator = SignalGenerator(
            microphones=microphones,
            sources=sources_pos,
            frequencies=[f],
            c0=343,
            amplitude=1.0
            )
        filename = f'{data_folder}/mic_signal_Xu2021_f{f:06d}Hz.npz'
        signal_generator.export(filename)
        
        # simple case with one source at the center of the grid
        sources_pos = [[ .0, .0, .0 ]]
        sources_pos = np.array(sources_pos)
        signal_generator = SignalGenerator(
            microphones=microphones,
            sources=sources_pos,
            frequencies=[f],
            c0=343,
            amplitude=1.0
            )
        filename = f'{data_folder}/mic_signal_center_f{f:06d}Hz.npz'
        signal_generator.export(filename)
        
        # simple case with two sources, not in the scan grid!
        sources_pos = [[ -.25, .0, .0 ],[+.25, 0, .0 ]]
        sources_pos = np.array(sources_pos)
        signal_generator = SignalGenerator(
            microphones=microphones,
            sources=sources_pos,
            frequencies=[f],
            c0=343,
            amplitude=1.0
            )
        filename = f'{data_folder}/mic_signal_double_f{f:06d}Hz.npz'
        signal_generator.export(filename)
    
    print('done')