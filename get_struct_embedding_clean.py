"""
Get Structure Embeddings - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils.get_struct_embeddings import get_structure_embeddings, batch_get_structure_embeddings

__all__ = ['get_structure_embeddings', 'batch_get_structure_embeddings']
