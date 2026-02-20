"""
Downstream EBM Evaluation - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from evaluation.downstream_ebm import evaluate_ebm, compute_similarity_matrix

__all__ = ['evaluate_ebm', 'compute_similarity_matrix']
