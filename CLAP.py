"""
CLAP (Contrastive Language-Protein Alignment) - Main entry point.
This file provides backward compatibility with the original GitHub repo structure.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.clap import main

if __name__ == "__main__":
    main()
