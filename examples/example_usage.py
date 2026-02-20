"""
Example usage of Protiformer models.
"""

import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import ProteinEditDecoder, ProteinTextModel
from utils import get_structure_embeddings, get_text_embeddings


def example_clap_usage():
    """Example: Using CLAP model for contrastive learning."""
    print("Example: CLAP Model Usage")
    print("-" * 50)
    
    # Initialize model
    text_dim = 768
    structure_dim = 768
    latent_dim = 256
    
    text2latent = torch.nn.Linear(text_dim, latent_dim)
    structure2latent = torch.nn.Linear(structure_dim, latent_dim)
    
    model = ProteinTextModel(text2latent, structure2latent)
    
    # Example embeddings
    batch_size = 4
    text_emb = torch.randn(batch_size, text_dim)
    struct_emb = torch.randn(batch_size, structure_dim)
    
    # Forward pass
    text_repr, struct_repr = model(text_emb, struct_emb)
    
    print(f"Input text embeddings shape: {text_emb.shape}")
    print(f"Input structure embeddings shape: {struct_emb.shape}")
    print(f"Output text representation shape: {text_repr.shape}")
    print(f"Output structure representation shape: {struct_repr.shape}")

def example_decoder_usage():
    """Example: Using ProteinEditDecoder for protein editing."""
    print("Example: ProteinEditDecoder Usage")
    print("-" * 50)
    
    # Initialize model
    model = ProteinEditDecoder(
        structure_emb_dim=768,
        text_emb_dim=128,
        hidden_dim=256,
        num_heads=4
    )
    
    # Example inputs
    batch_size = 2
    num_nodes = 100
    
    structure_emb = torch.randn(batch_size, num_nodes, 768)
    text_emb = torch.randn(batch_size, 128)
    node_features = torch.randn(batch_size, num_nodes, 50)
    edge_index = torch.randint(0, num_nodes, (batch_size, 2, 200))
    edit_instructions = [
        "Increase alpha helices",
        "Add more beta sheets"
    ]
    node_mask = torch.ones(batch_size, num_nodes, dtype=torch.bool)
    
    # Forward pass
    coords, aa_probs = model(
        structure_emb, text_emb, node_features, edge_index,
        edit_instructions, node_mask
    )
    
    print(f"Input structure embeddings shape: {structure_emb.shape}")
    print(f"Input text embeddings shape: {text_emb.shape}")
    print(f"Output coordinates shape: {coords.shape}")
    print(f"Output amino acid probabilities shape: {aa_probs.shape}")


def example_embeddings_usage():
    """Example: Generating embeddings from PDB files and text."""
    print("Example: Generating Embeddings")
    print("-" * 50)
    
    print("Note: This requires actual PDB files and Prot2Text model.")
    print("Uncomment the code below to use with real data:\n")
    
    # # Generate structure embeddings from PDB
    # pdb_path = "example.pdb"
    # struct_emb = get_structure_embeddings(pdb_path)
    # print(f"Structure embeddings shape: {struct_emb.shape}")
    
    # # Generate text embeddings
    # description = "This protein functions as an enzyme"
    # text_emb = get_text_embeddings(description)
    # print(f"Text embeddings shape: {text_emb.shape}")
    


if __name__ == "__main__":
    print("=" * 50)
    print("Protiformer Example Usage")
    print("=" * 50)
    print()
    
    example_clap_usage()
    example_decoder_usage()
    example_embeddings_usage()
    
    print("=" * 50)
    print("All examples completed!")
    print("=" * 50)
