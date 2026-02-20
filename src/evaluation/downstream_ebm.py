import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import Tuple, Optional


class JointProjectionHead(nn.Module):
    def __init__(self, input_dim=768 * 2, hidden_dim=512, output_dim=128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, text_emb, struct_emb):
        joint_emb = torch.cat([text_emb, struct_emb], dim=-1)
        return self.projection(joint_emb)


def evaluate_ebm(model_path: str,
                text_embeddings_path: str,
                structure_embeddings_path: str,
                device=None,
                output_dir: str = "outputs"):
    """Load EBM checkpoint, project text/struct embeddings, save to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = JointProjectionHead().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    text_data = torch.load(text_embeddings_path, map_location=device)
    if isinstance(text_data, dict) and 'embeddings' in text_data:
        text_embeddings = text_data['embeddings'].to(torch.float32)
    else:
        text_embeddings = text_data.to(torch.float32)

    struct_data = torch.load(structure_embeddings_path, map_location=device)
    if isinstance(struct_data, dict):
        structure_embeddings = torch.stack([v.squeeze(0) for v in struct_data.values()]).to(device)
    else:
        structure_embeddings = struct_data.to(device)

    with torch.no_grad():
        projected_text = model(text_embeddings, structure_embeddings)
        projected_struct = model(structure_embeddings, text_embeddings)

    torch.save({"projected_text": projected_text.cpu()},
               os.path.join(output_dir, "projected_text.pt"))
    torch.save({"projected_struct": projected_struct.cpu()},
               os.path.join(output_dir, "projected_struct.pt"))
    print(f"Projected embeddings saved to {output_dir}")

    return projected_text, projected_struct


def compute_similarity_matrix(text_embeddings: torch.Tensor,
                              struct_embeddings: torch.Tensor,
                              top_k: int = 5,
                              batch_size: int = 512,
                              output_path: Optional[str] = None):
    """Cosine similarity between text and struct embeddings, batched. Returns top_k indices and scores per text."""
    text_repr = F.normalize(text_embeddings, p=2, dim=-1)
    struct_repr = F.normalize(struct_embeddings, p=2, dim=-1)
    num_texts = text_repr.shape[0]
    num_structs = struct_repr.shape[0]

    similarity_matrix = np.zeros((num_texts, num_structs), dtype=np.float32)
    for i in tqdm(range(0, num_texts, batch_size), desc="Computing similarity"):
        text_batch = text_repr[i:i + batch_size]
        sim_batch = torch.matmul(text_batch, struct_repr.T).cpu().numpy()
        similarity_matrix[i:i + batch_size] = sim_batch

    top_indices = np.argpartition(-similarity_matrix, top_k, axis=1)[:, :top_k]
    top_indices = top_indices[
        np.arange(top_indices.shape[0])[:, None],
        np.argsort(-similarity_matrix[np.arange(top_indices.shape[0])[:, None], top_indices], axis=1)
    ]
    top_scores = np.take_along_axis(similarity_matrix, top_indices, axis=1)

    if output_path:
        np.save(f"{output_path}_indices.npy", top_indices)
        np.save(f"{output_path}_scores.npy", top_scores)

    return top_indices, top_scores
