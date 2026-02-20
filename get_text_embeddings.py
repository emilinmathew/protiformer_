"""
Get Text Embeddings - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils.get_text_embeddings import get_text_embeddings, batch_get_text_embeddings

__all__ = ['get_text_embeddings', 'batch_get_text_embeddings']
