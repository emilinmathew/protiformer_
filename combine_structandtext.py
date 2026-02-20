"""
Combine Structure and Text Embeddings - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils.combine_embeddings import combine_struct_and_text, align_embeddings

__all__ = ['combine_struct_and_text', 'align_embeddings']
