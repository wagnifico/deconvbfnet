#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, importlib, warnings
from multiprocessing import current_process
is_main = current_process().name == 'MainProcess' 
if is_main:
    VERSION = os.popen(
        'git --git-dir={:}/../.git describe --tags'.format(
            os.path.dirname(__file__))
            ).read()
    # displays deconvnetlib's version on the terminal
    print(f'\nLoading deconvnetlib...\ncurrent version: {VERSION}')

# neural network base functions and classes
import deconvnetlib.callbacks
import deconvnetlib.dataset
import deconvnetlib.modules
import deconvnetlib.network

# for dealing with the fields
import deconvnetlib.loader
import deconvnetlib.tools
import deconvnetlib.visualize
