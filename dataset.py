#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Dataset definition

Wagner
2021-03-09

"""

import numpy as np

import torch
from torch.utils.data import Dataset

class DeconvNetDataset(Dataset):
    
    def __init__(self, filename):
        data_np = np.load(filename)
        
        n_cases, _, grid_nx, grid_y = data_np.shape
        
        # splitting the different cases
        # batch, (in, output), channel, nx, ny
        data_pt = torch.tensor(data_np, dtype=torch.float32)
        # adding extra dimension (single channel)
        data_pt = data_pt.unsqueeze(2)
        
        # normalizing the beamforming map
        norm = lambda X: (X - torch.mean(X))/torch.max(torch.abs(X))        
        # doing in a loop so I'm sure it works, later do it smarter
        for n in range(n_cases):
            data_pt[n,0,0,:,:] = norm(data_pt[n,0,0,:,:])
            
        self.data = data_pt
    
    def __len__(self):
        return self.data.shape[0]
    
    def __getitem__(self, idx):
        return self.data[idx,0], self.data[idx,1]

