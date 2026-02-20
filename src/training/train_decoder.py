import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split
import argparse
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.decoder import ProteinEditDecoder, consistency_loss, rmsd_loss, smoothness_loss


def collate_fn(batch):
    structure_embs, text_embs, node_features_list, edge_indices, pdb_keys = zip(*batch)
    structure_embs = pad_sequence(structure_embs, batch_first=True, padding_value=0)
    node_features = pad_sequence(node_features_list, batch_first=True, padding_value=0)
    max_edges = max(ei.shape[1] for ei in edge_indices)
    edge_indices_padded = [
        torch.cat([ei, torch.full((2, max_edges - ei.shape[1]), -1, dtype=torch.long)], dim=1)
        if ei.shape[1] < max_edges else ei
        for ei in edge_indices
    ]
    edge_indices = torch.stack(edge_indices_padded, dim=0)
    text_embs = torch.stack(text_embs)
    node_mask = (structure_embs.abs().sum(dim=-1) > 0)
    return structure_embs, text_embs, node_features, edge_indices, node_mask, pdb_keys


def train_epoch(model, dataloader, optimizer, device, args):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Training"):
        structure_embs, text_embs, node_features, edge_indices, node_mask, pdb_keys = batch
        structure_embs = structure_embs.to(device)
        text_embs = text_embs.to(device)
        node_features = node_features.to(device)
        edge_indices = edge_indices.to(device)
        node_mask = node_mask.to(device)
        edit_instructions = [args.edit_instruction] * len(pdb_keys)
        pred_coords, aa_probs = model(
            structure_embs, text_embs, node_features, edge_indices,
            edit_instructions, node_mask
        )
        loss_rmsd = rmsd_loss(pred_coords, node_mask)
        loss_smoothness = smoothness_loss(pred_coords, node_mask)
        loss_consistency = consistency_loss(pred_coords, structure_embs, node_mask)
        loss_consistency = loss_consistency / (loss_consistency.detach() + 1e-8)
        loss = (args.rmsd_weight * loss_rmsd +
                args.smoothness_weight * loss_smoothness +
                args.consistency_weight * loss_consistency)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def validate(model, dataloader, device, args):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            structure_embs, text_embs, node_features, edge_indices, node_mask, pdb_keys = batch
            
            structure_embs = structure_embs.to(device)
            text_embs = text_embs.to(device)
            node_features = node_features.to(device)
            edge_indices = edge_indices.to(device)
            node_mask = node_mask.to(device)
            
            edit_instructions = [args.edit_instruction] * len(pdb_keys)
            
            pred_coords, aa_probs = model(
                structure_embs, text_embs, node_features, edge_indices,
                edit_instructions, node_mask
            )
            
            loss_rmsd = rmsd_loss(pred_coords, node_mask)
            loss_smoothness = smoothness_loss(pred_coords, node_mask)
            loss_consistency = consistency_loss(pred_coords, structure_embs, node_mask)
            loss_consistency = loss_consistency / (loss_consistency.detach() + 1e-8)
            
            loss = (args.rmsd_weight * loss_rmsd + 
                    args.smoothness_weight * loss_smoothness + 
                    args.consistency_weight * loss_consistency)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description='Train ProteinEditDecoder')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Path to dataset file (.pt)')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                       help='Output directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--structure_emb_dim', type=int, default=768)
    parser.add_argument('--text_emb_dim', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--edit_instruction', type=str, default='Increase alpha helices')
    parser.add_argument('--rmsd_weight', type=float, default=1.0)
    parser.add_argument('--smoothness_weight', type=float, default=0.5)
    parser.add_argument('--consistency_weight', type=float, default=0.5)
    
    args = parser.parse_args()
    print("Loading dataset...")
    data = torch.load(args.dataset_path, weights_only=False)
    dataset = []
    for pdb_key, entry in data.items():
        graph_data = entry["graph_data"]
        structure_emb = torch.tensor(graph_data["node_embeddings"], dtype=torch.float32)
        text_emb = torch.tensor(entry["text_embedding"], dtype=torch.float32)
        node_features = torch.tensor(graph_data["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(graph_data["edge_index"], dtype=torch.long)
        dataset.append((structure_emb, text_emb, node_features, edge_index, pdb_key))
    
    train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42)
    val_data, test_data = train_test_split(test_data, test_size=0.5, random_state=42)
    
    print(f"Dataset split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, 
                             collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                           collate_fn=collate_fn)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = ProteinEditDecoder(
        structure_emb_dim=args.structure_emb_dim,
        text_emb_dim=args.text_emb_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    best_val_loss = float('inf')
    os.makedirs(args.output_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, device, args)
        val_loss = validate(model, val_loader, device, args)
        
        scheduler.step(val_loss)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
            print("Saved best model")
    print("Training complete")


if __name__ == "__main__":
    main()
