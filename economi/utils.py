"""
Utility functions for training and configuration management.
Inspired by minGPT's lightweight and flexible approach.
"""

import os
import sys
import json
import random
from ast import literal_eval

import numpy as np
import torch
from torch.utils.data import DataLoader

# -----------------------------------------------------------------------------

def set_seed(seed):
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: int, random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(config):
    """
    Setup logging directory and save configuration.
    Creates work_dir if it doesn't exist and saves config + command-line args.
    
    Args:
        config: CfgNode, configuration object with system.work_dir attribute
    """
    work_dir = config.system.work_dir
    # create the work directory if it doesn't already exist
    os.makedirs(work_dir, exist_ok=True)
    # log the args (if any)
    with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
        f.write(' '.join(sys.argv))
    # log the config itself
    with open(os.path.join(work_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))

# -----------------------------------------------------------------------------

class CfgNode:
    """
    A lightweight configuration class inspired by yacs.
    
    Usage:
        C = CfgNode()
        C.learning_rate = 0.001
        C.model = CfgNode()
        C.model.n_layer = 12
        
        # Convert to dict
        d = C.to_dict()
        
        # Merge from command line
        C.merge_from_args(['--learning_rate=0.0001', '--model.n_layer=24'])
    """
    
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    
    def __setattr__(self, k, v):
        # convert dict to CfgNode recursively
        if isinstance(v, dict):
            v = CfgNode(**v)
        self.__dict__[k] = v
    
    def __getattr__(self, k):
        # default behavior for missing attributes
        raise AttributeError(f"CfgNode has no attribute '{k}'")
    
    def __str__(self):
        return self._str_helper(0)
    
    def _str_helper(self, indent):
        """Recursive helper for pretty printing"""
        parts = []
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                parts.append(f"{' ' * indent}{k}:")
                parts.append(v._str_helper(indent + 2))
            else:
                parts.append(f"{' ' * indent}{k}: {v}")
        return '\n'.join(parts)
    
    def to_dict(self):
        """Convert CfgNode to nested dictionary"""
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                result[k] = v.to_dict()
            else:
                result[k] = v
        return result
    
    def merge_from_dict(self, d):
        """Merge from a dictionary"""
        for k, v in d.items():
            if isinstance(v, dict):
                if k in self.__dict__ and isinstance(self.__dict__[k], CfgNode):
                    self.__dict__[k].merge_from_dict(v)
                else:
                    self.__dict__[k] = CfgNode(**v)
            else:
                self.__dict__[k] = v
    
    def merge_from_args(self, args):
        """
        Update the configuration from a list of strings that is expected
        to come from the command line, i.e. sys.argv[1:].

        The arguments are expected to be in the form of `--arg=value`, and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32
        """
        for arg in args:

            keyval = arg.split('=')
            assert len(keyval) == 2, "expecting each override arg to be of form --arg=value, got %s" % arg
            key, val = keyval # unpack

            # first translate val into a python object
            try:
                val = literal_eval(val)
                """
                need some explanation here.
                - if val is simply a string, literal_eval will throw a ValueError
                - if val represents a thing (like an int, float, True, False, etc.) it will get created
                """
            except ValueError:
                pass

            # find the appropriate object to set the attribute on
            # e.g. for --model.n_layer=10, we want to set config.model.n_layer = 10
            assert key[:2] == '--', "expecting each override arg to start with --, got %s" % arg
            key = key[2:] # strip --
            keys = key.split('.')
            obj = self
            for k in keys[:-1]:
                obj = getattr(obj, k)
            leaf_key = keys[-1]

            # ensure that this attribute exists
            if not hasattr(obj, leaf_key):
                print(f"Warning: {key} does not exist in config, creating it")
            
            # set the attribute
            setattr(obj, leaf_key, val)

# -----------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(encoder, dataset, batch_size=64, device='cpu'):
    """
    Extract embeddings from trained encoder.
    
    Args:
        encoder: trained Encoder model
        dataset: EconomicWindowDataset (returns input_window, target, metadata)
        batch_size: batch size for extraction
        device: device to run on
    
    Returns:
        embeddings: (n_samples, d_model) numpy array
        metadata: list of metadata dicts
    """
    encoder.eval()
    encoder = encoder.to(device)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    all_embeddings = []
    all_metadata = []
    
    for input_window, target, metadata in loader:
        input_window = input_window.to(device)
        
        # Get embeddings from encoder
        embeddings = encoder(input_window)  # (batch, 128)
        
        all_embeddings.append(embeddings.cpu().numpy())
        all_metadata.extend(metadata)
    
    embeddings = np.concatenate(all_embeddings, axis=0)
    
    print(f"Extracted {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
    
    return embeddings, all_metadata