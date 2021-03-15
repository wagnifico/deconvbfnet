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
        
        # norm = lambda X: (X - torch.mean(X))/torch.std(X)
        norm = lambda X: (X - torch.mean(X))/torch.max(torch.abs(X))
        
        # doing in a loop so I'm sure it works, later do it smarter
        for n in range(n_cases):
            data_pt[n,0,0,:,:] = norm(data_pt[n,0,0,:,:])
            
            # multiplying the source mqpping by the number of grid points
            # so the null solution is not advantageous?
            # data_pt[n,1,0,:,:] = data_pt[n,1,0,:,:]*torch.max(data_pt[n,0,0,:,:])

            # adpating target to HingeEmbeddingLoss
            # orig_target = data_pt[n,1,0,:,:]
            # orig_target[ orig_target == 0] = -1
            # data_pt[n,1,0,:,:] = orig_target
            
        self.data = data_pt
    
    def __len__(self):
        return self.data.shape[0]
    
    def __getitem__(self, idx):
        return self.data[idx,0], self.data[idx,1]

