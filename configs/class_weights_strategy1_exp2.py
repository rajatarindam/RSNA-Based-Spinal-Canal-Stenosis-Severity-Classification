"""
Manual class weights for Strategy 1 - Experiment 2
"""

import torch

CLASS_WEIGHTS = torch.tensor(

    [

        0.5128,

        2.5,

        2.5,

    ],

    dtype=torch.float32,

)