import torch
from transformers import AutoModel
from graphein.protein.config import ProteinGraphConfig, DSSPConfig
from prot2text.pdb2graph import PDB2Graph
from functools import partial
from graphein.protein.features.nodes.amino_acid import (
    amino_acid_one_hot, meiler_embedding, expasy_protein_scale,
    hydrogen_bond_acceptor, hydrogen_bond_donor
)
from graphein.protein.features.nodes.dssp import phi, psi, asa, rsa, secondary_structure
from graphein.protein.edges.distance import (
    add_peptide_bonds,
    add_hydrogen_bond_interactions,
    add_distance_threshold,
)


def get_structure_embeddings(pdb_path, device=None, model_name="habdine/Prot2Text-Base-v1-1"):
    """Get node-level structure embeddings from a PDB via Prot2Text encoder."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {
        "node_metadata_functions": [
            amino_acid_one_hot,
            expasy_protein_scale,
            meiler_embedding,
            hydrogen_bond_acceptor,
            hydrogen_bond_donor
        ],
        "edge_construction_functions": [
            add_peptide_bonds,
            add_hydrogen_bond_interactions,
            partial(add_distance_threshold, long_interaction_threshold=3, threshold=10.),
        ],
        "graph_metadata_functions": [asa, phi, psi, secondary_structure, rsa],
        "dssp_config": DSSPConfig()
    }
    config = ProteinGraphConfig(**config)

    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model = model.to(device)

    graph_creator = PDB2Graph(root=".", output_folder="graph_embeddings", config=config)
    graph = graph_creator.create_pyg_graph(pdb_path)
    graph = graph.to(device)

    if hasattr(graph, 'edge_type'):
        if isinstance(graph.edge_type, torch.Tensor) and graph.edge_type.dim() > 1:
            graph.edge_type = torch.argmax(graph.edge_type, dim=1)

    with torch.no_grad():
        embeddings = model.encoder(graph.x, graph.edge_index, graph.edge_type, graph.batch)
        graph_embedding = embeddings.squeeze(1)

    return graph_embedding.cpu()


def batch_get_structure_embeddings(pdb_paths, device=None, batch_size=32):
    """Run get_structure_embeddings over a list of PDB paths. Returns dict path -> embeddings."""
    embeddings_dict = {}
    for i in range(0, len(pdb_paths), batch_size):
        batch_paths = pdb_paths[i:i + batch_size]
        for pdb_path in batch_paths:
            try:
                embeddings_dict[pdb_path] = get_structure_embeddings(pdb_path, device)
            except Exception as e:
                print(f"Error processing {pdb_path}: {e}")
    return embeddings_dict
