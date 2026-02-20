"""
Protein Text Model - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.protein_text_model import ProteinTextModel

__all__ = ['ProteinTextModel']
