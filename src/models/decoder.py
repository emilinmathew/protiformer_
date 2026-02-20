import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from transformers import AutoModel, AutoTokenizer


class EditAwareGAT(GATConv):
    def __init__(self, in_channels, out_channels, heads=1, concat=True, dropout=0.0):
        super().__init__(in_channels, out_channels, heads=heads, concat=concat, dropout=dropout)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, edge_index, edit_emb):
        if edit_emb.shape[1] != x.shape[0]:
            edit_emb = edit_emb.reshape(-1, edit_emb.shape[-1])
        x = x + edit_emb
        x = super().forward(x, edge_index)
        return x


class ProteinEditDecoder(nn.Module):
    def __init__(self, model_name='allenai/scibert_scivocab_uncased',
                 structure_emb_dim=128, text_emb_dim=128, hidden_dim=256, num_heads=4):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.edit_encoder = AutoModel.from_pretrained(model_name)
        self.edit_dim = self.edit_encoder.config.hidden_size
        self.structure_proj = nn.Linear(structure_emb_dim, hidden_dim)
        self.text_proj = nn.Linear(text_emb_dim, hidden_dim)
        self.edit_proj = nn.Linear(self.edit_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        self.gnn_layers = nn.ModuleList([
            EditAwareGAT(hidden_dim, hidden_dim, heads=4, concat=False),
            EditAwareGAT(hidden_dim, hidden_dim, heads=4, concat=False)
        ])
        self.node_projection = nn.Linear(hidden_dim * 3, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads)
        self.coord_pred = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.aa_pred = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 20)
        )

    def encode_edit_instruction(self, edit_instructions):
        inputs = self.tokenizer(edit_instructions, padding=True, truncation=True, 
                               max_length=512, return_tensors="pt").to(next(self.parameters()).device)
        outputs = self.edit_encoder(**inputs)
        return outputs.last_hidden_state[:, 0]

    def forward(self, structure_emb, text_emb, node_features, edge_index,
                edit_instructions=None, node_mask=None):
        batch_size, num_nodes, _ = structure_emb.shape
        struct_features = self.structure_proj(structure_emb)
        text_features = self.text_proj(text_emb)
        if edit_instructions is None:
            edit_instructions = [""] * batch_size
        
        encoded_inputs = self.tokenizer(edit_instructions, padding=True, truncation=True, 
                                        return_tensors="pt")
        encoded_inputs = {key: value.to(text_emb.device) for key, value in encoded_inputs.items()}
        edit_emb = self.edit_encoder(**encoded_inputs).last_hidden_state[:, 0, :]
        edit_emb = self.edit_proj(edit_emb)
        edit_emb = edit_emb.unsqueeze(1)

        # Expand structure, text, and edit features to per-node embeddings
        text_features = text_features.unsqueeze(1).expand(-1, num_nodes, -1)
        edit_features = edit_emb.expand(-1, num_nodes, -1)
        
        # Ensure node_mask is available
        if node_mask is None:
            node_mask = (structure_emb.abs().sum(dim=-1) > 0)

        # Stack for Transformer Input
        combined = torch.cat([
            struct_features,
            text_features,
            edit_features
        ], dim=-1)

        # Transform into per-node embeddings
        node_embeddings = self.node_projection(combined)

        # Mask out padded nodes
        node_embeddings = node_embeddings * node_mask.unsqueeze(-1)

        # Flatten batch & num_nodes for GNN
        node_embeddings = node_embeddings.view(-1, self.hidden_dim)

        # Handle padded edge index
        valid_edges = (edge_index >= 0).all(dim=0)
        edge_index = edge_index[:, valid_edges]
        edge_index = edge_index[:, edge_index.min(dim=0)[0] >= 0]

        # Apply Edit-Aware GNN Layers
        for gnn_layer in self.gnn_layers:
            node_embeddings = gnn_layer(node_embeddings, edge_index, edit_features)
            node_embeddings = F.relu(node_embeddings)

        # Reshape back to (batch, num_nodes, hidden_dim)
        node_embeddings = node_embeddings.view(batch_size, num_nodes, -1)
        text_ebm = self.text_proj(text_emb)
        global_text_edit = torch.cat([
            text_ebm.unsqueeze(1),
            edit_emb  
        ], dim=1)

        # Compute attention scores
        global_attn_scores = torch.bmm(node_embeddings, global_text_edit.transpose(1, 2))

        # Use a softer approach to masking in attention
        attention_mask = (1.0 - node_mask.float().unsqueeze(-1)) * -10000.0
        global_attn_scores = global_attn_scores + attention_mask
        global_attn_weights = F.softmax(global_attn_scores, dim=2)

        # Apply Attention Weights
        weighted_global = torch.bmm(global_attn_weights, global_text_edit)

        # Cross Attention for Structural Features
        struct_attn_output, _ = self.cross_attn(
            node_embeddings.permute(1, 0, 2),
            text_features.permute(1, 0, 2),
            text_features.permute(1, 0, 2)
        )

        struct_attn_output = struct_attn_output.permute(1, 0, 2)

        # Combine Node Embeddings
        combined_features = node_embeddings + weighted_global + struct_attn_output

        # Use Combined Features for Prediction
        coords = self.coord_pred(combined_features)
        aa_logits = self.aa_pred(combined_features)

        # Mask AA logits
        aa_logits = aa_logits * node_mask.unsqueeze(-1)

        # Apply softmax only on valid nodes
        aa_probs = torch.zeros_like(aa_logits)
        for i in range(batch_size):
            valid_idx = node_mask[i]
            if valid_idx.sum() > 0:
                aa_probs[i, valid_idx] = F.softmax(aa_logits[i, valid_idx], dim=-1)

        # Mask out padding in final outputs
        coords = coords * node_mask.unsqueeze(-1)
        aa_probs = aa_probs * node_mask.unsqueeze(-1)

        return coords, aa_probs


def consistency_loss(pred_coords, struct_embeddings, node_mask):
    """
    Ensures that predicted coordinates are consistent with node embeddings.
    
    Args:
        pred_coords: (batch_size, num_nodes, 3)
        struct_embeddings: (batch_size, num_nodes, embedding_dim)
        node_mask: (batch_size, num_nodes) - Binary mask indicating valid nodes
    """
    batch_size, num_nodes, _ = pred_coords.shape

    # Ensure struct_embeddings has the same shape as pred_coords
    struct_embeddings = struct_embeddings[:, :num_nodes, :]
    node_mask = node_mask[:, :num_nodes]

    # Mask out invalid nodes
    pred_coords = pred_coords * node_mask.unsqueeze(-1)
    struct_embeddings = struct_embeddings * node_mask.unsqueeze(-1)

    # Compute pairwise Euclidean distances in coordinate space
    coord_dists = torch.cdist(pred_coords, pred_coords, p=2)

    # Compute pairwise cosine similarity in embedding space
    embed_norm = F.normalize(struct_embeddings, p=2, dim=-1)
    embed_sims = torch.bmm(embed_norm, embed_norm.transpose(1, 2))

    # Multiply distance and similarity to penalize inconsistent 3D locations
    loss_matrix = coord_dists * embed_sims

    # Remove self-comparisons
    mask = torch.eye(loss_matrix.shape[1], device=loss_matrix.device).bool().unsqueeze(0)
    loss_matrix = loss_matrix.masked_fill(mask, 0)

    # Average over valid entries
    valid_counts = node_mask.sum(dim=-1).float() - 1
    loss = loss_matrix.sum(dim=[1, 2]) / (valid_counts * valid_counts.clamp(min=1))

    return loss.mean()


def rmsd_loss(pred_coords, node_mask):
    """Calculate RMSD loss for predicted coordinates."""
    valid_nodes = node_mask.sum().item()
    if valid_nodes == 0:
        return torch.tensor(0.0, device=pred_coords.device)
    
    batch_size = pred_coords.shape[0]
    loss = torch.tensor(0.0, device=pred_coords.device)
    
    for b in range(batch_size):
        valid_coords = pred_coords[b, node_mask[b]]
        if valid_coords.shape[0] <= 1:
            continue
            
        # Center the coordinates
        centered_coords = valid_coords - valid_coords.mean(dim=0, keepdim=True)
        # Calculate RMSD for this protein
        rmsd = torch.sqrt(torch.mean(torch.sum(centered_coords**2, dim=1)) + 1e-8)
        loss += rmsd
    
    return loss / batch_size if batch_size > 0 else torch.tensor(0.0, device=pred_coords.device)


def smoothness_loss(pred_coords, node_mask):
    """Calculate smoothness loss for predicted coordinates."""
    batch_size = pred_coords.shape[0]
    total_loss = torch.tensor(0.0, device=pred_coords.device)
    valid_batch_count = 0
    
    for b in range(batch_size):
        valid_mask = node_mask[b]
        valid_count = valid_mask.sum().item()
        
        if valid_count <= 1:
            continue
            
        valid_coords = pred_coords[b, valid_mask]
        
        # Calculate pairwise distances between valid nodes
        diffs = valid_coords.unsqueeze(1) - valid_coords.unsqueeze(0)
        distances = torch.norm(diffs, dim=2)
        
        # Calculate mean distance (excluding self-distances)
        diag_mask = ~torch.eye(valid_count, dtype=torch.bool, device=distances.device)
        total_loss += torch.sum(distances * diag_mask.float()) / (diag_mask.float().sum() + 1e-8)
        valid_batch_count += 1
    
    return total_loss / valid_batch_count if valid_batch_count > 0 else torch.tensor(0.0, device=pred_coords.device)
