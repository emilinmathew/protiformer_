import torch
from typing import Dict, Union


def combine_struct_and_text(struct_embeddings: Union[torch.Tensor, Dict],
                           text_embeddings: Union[torch.Tensor, Dict],
                           method='concat'):
    """Combine structure and text embeddings. method: 'concat', 'add', or 'multiply'."""
    if isinstance(struct_embeddings, dict):
        struct_embeddings = torch.stack([v.squeeze(0) for v in struct_embeddings.values()])

    if isinstance(text_embeddings, dict):
        if 'embeddings' in text_embeddings:
            text_embeddings = text_embeddings['embeddings']
        else:
            text_embeddings = torch.stack([
                v.squeeze(0) if isinstance(v, torch.Tensor) else v
                for v in text_embeddings.values()
            ])

    assert len(struct_embeddings) == len(text_embeddings), \
        f"Mismatch: {len(struct_embeddings)} structures vs {len(text_embeddings)} texts"

    if method == 'concat':
        combined = torch.cat([struct_embeddings, text_embeddings], dim=-1)
    elif method == 'add':
        min_dim = min(struct_embeddings.shape[-1], text_embeddings.shape[-1])
        combined = struct_embeddings[..., :min_dim] + text_embeddings[..., :min_dim]
    elif method == 'multiply':
        min_dim = min(struct_embeddings.shape[-1], text_embeddings.shape[-1])
        combined = struct_embeddings[..., :min_dim] * text_embeddings[..., :min_dim]
    else:
        raise ValueError(f"Unknown combination method: {method}")

    return combined


def align_embeddings(struct_embeddings: Dict, text_embeddings: Dict):
    """Align struct and text embeddings by shared keys. Returns (aligned_struct, aligned_text, keys)."""
    common_keys = sorted(set(struct_embeddings.keys()) & set(text_embeddings.keys()))
    aligned_struct = []
    aligned_text = []

    for key in common_keys:
        struct_emb = struct_embeddings[key]
        text_emb = text_embeddings[key]

        if isinstance(struct_emb, torch.Tensor):
            aligned_struct.append(struct_emb.squeeze(0) if struct_emb.dim() > 1 else struct_emb)
        else:
            aligned_struct.append(torch.tensor(struct_emb))

        if isinstance(text_emb, torch.Tensor):
            aligned_text.append(text_emb.squeeze(0) if text_emb.dim() > 1 else text_emb)
        else:
            aligned_text.append(torch.tensor(text_emb))

    return torch.stack(aligned_struct), torch.stack(aligned_text), common_keys
