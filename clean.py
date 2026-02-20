"""
Utility script for cleaning and preprocessing data.
"""

import os
import torch
from typing import Dict, List


def clean_embeddings(embeddings_path: str, output_path: str = None):
    """
    Clean embeddings file by removing NaN and Inf values.
    
    Args:
        embeddings_path: Path to embeddings file
        output_path: Optional output path (default: overwrite input)
    """
    data = torch.load(embeddings_path, map_location='cpu')
    
    if isinstance(data, dict):
        cleaned = {}
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                # Remove NaN and Inf
                value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
            cleaned[key] = value
        data = cleaned
    elif isinstance(data, torch.Tensor):
        data = torch.nan_to_num(data, nan=0.0, posinf=1e6, neginf=-1e6)
    
    output_path = output_path or embeddings_path
    torch.save(data, output_path)


def remove_duplicates(embeddings_dict: Dict, keys_list: List[str] = None):
    """
    Remove duplicate embeddings based on keys.
    
    Args:
        embeddings_dict: Dictionary of embeddings
        keys_list: Optional list of keys to keep
        
    Returns:
        cleaned_dict: Dictionary with duplicates removed
    """
    if keys_list:
        return {k: embeddings_dict[k] for k in keys_list if k in embeddings_dict}
    
    # Remove duplicates by keeping first occurrence
    seen = set()
    cleaned = {}
    for key, value in embeddings_dict.items():
        if key not in seen:
            seen.add(key)
            cleaned[key] = value
    
    return cleaned


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Clean embeddings file')
    parser.add_argument('input_path', type=str, help='Path to input embeddings file')
    parser.add_argument('--output_path', type=str, default=None, help='Output path (default: overwrite input)')
    parser.add_argument('--remove_nan', action='store_true', help='Remove NaN and Inf values')
    
    args = parser.parse_args()
    
    if args.remove_nan:
        clean_embeddings(args.input_path, args.output_path)
    else:
        print("Use --remove_nan flag to clean embeddings")
