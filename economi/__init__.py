"""
economi: Economic Mechanistic Interpretability

A PyTorch implementation for interpreting economic time series models using
mechanistic interpretability techniques (sparse autoencoders, attention analysis).

Inspired by minGPT's clean, educational approach to neural network design.
"""

from . import models, analyzers, trainers, visualizations, data, utils

__all__ = [
    'analyzers',
    'data',
    'models',
    'visualizations',
    'trainers',
    'utils'
]