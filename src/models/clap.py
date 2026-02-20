import os
import random
import numpy as np
import argparse
from tqdm import tqdm
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset

try:
    from .protein_text_model import ProteinTextModel
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.models.protein_text_model import ProteinTextModel


def cycle_index(num, shift):
    arr = torch.arange(num) + shift
    arr[-shift:] = torch.arange(shift)
    return arr


def contrastive_loss(X, Y, args):
    if args.normalize:
        X = F.normalize(X, dim=-1)
        Y = F.normalize(Y, dim=-1)

    if args.CL_loss == 'EBM_NCE':
        criterion = nn.BCEWithLogitsLoss()
        neg_Y = torch.cat([Y[cycle_index(len(Y), i + 1)] for i in range(args.CL_neg_samples)], dim=0)
        neg_X = X.repeat((args.CL_neg_samples, 1))

        pred_pos = torch.sum(X * Y, dim=1) / args.T
        pred_neg = torch.sum(neg_X * neg_Y, dim=1) / args.T

        loss_pos = criterion(pred_pos, torch.ones(len(pred_pos)).to(pred_pos.device))
        loss_neg = criterion(pred_neg, torch.zeros(len(pred_neg)).to(pred_neg.device))
        CL_loss = (loss_pos + args.CL_neg_samples * loss_neg) / (1 + args.CL_neg_samples)

        CL_acc = (torch.sum(pred_pos > 0).float() + torch.sum(pred_neg < 0).float()) / \
                 (len(pred_pos) + len(pred_neg))
        CL_acc = CL_acc.detach().cpu().item()

    elif args.CL_loss == 'InfoNCE':
        criterion = nn.CrossEntropyLoss()
        B = X.size()[0]
        logits = torch.mm(X, Y.transpose(1, 0))  # B*B
        logits = torch.div(logits, args.T)
        labels = torch.arange(B).long().to(logits.device)  # B*1

        CL_loss = criterion(logits, labels)
        pred = logits.argmax(dim=1, keepdim=False)
        CL_acc = pred.eq(labels).sum().detach().cpu().item() * 1. / B

    else:
        raise ValueError(f"Unknown contrastive loss type: {args.CL_loss}")

    return CL_loss, CL_acc


class EmbeddingsDataset(Dataset):
    def __init__(self, text_embeddings_path, structure_embeddings_path):
        super().__init__()
        try:
            text_data = torch.load(text_embeddings_path, map_location='cpu')
            if isinstance(text_data, dict) and 'embeddings' in text_data:
                self.text_embeddings = text_data['embeddings']
            else:
                self.text_embeddings = text_data
            print(f"Loaded text embeddings with shape: {self.text_embeddings.shape}")
        except Exception as e:
            raise Exception(f"Error loading text embeddings from {text_embeddings_path}: {e}")
        try:
            struct_data = torch.load(structure_embeddings_path, map_location='cpu')
            if isinstance(struct_data, dict):
                self.structure_embeddings = torch.stack([v.squeeze(0) for v in struct_data.values()])
            else:
                self.structure_embeddings = struct_data
            print(f"Loaded structure embeddings with shape: {self.structure_embeddings.shape}")
        except Exception as e:
            raise Exception(f"Error loading structure embeddings from {structure_embeddings_path}: {e}")
        assert len(self.text_embeddings) == len(self.structure_embeddings), \
            f"Mismatch in number of embeddings: {len(self.text_embeddings)} texts vs {len(self.structure_embeddings)} structures"
        
        self.dataset_size = len(self.text_embeddings)
        print(f"Dataset initialized with {self.dataset_size} samples")

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        return {
            "text_embeddings": self.text_embeddings[idx],
            "structure_embeddings": self.structure_embeddings[idx]
        }


def train_epoch(model, dataloader, optimizer, device, args, use_amp=False):
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()
    
    model.train()
    accum_loss, accum_acc = 0, 0
    
    iterator = tqdm(dataloader) if args.verbose else dataloader
    
    for batch_idx, batch in enumerate(iterator):
        text_embeddings = batch["text_embeddings"].to(device)
        structure_embeddings = batch["structure_embeddings"].to(device)
        
        if use_amp:
            with torch.cuda.amp.autocast():
                description_repr, structure_repr = model(text_embeddings, structure_embeddings)
                loss_01, acc_01 = contrastive_loss(description_repr, structure_repr, args)
                loss_02, acc_02 = contrastive_loss(structure_repr, description_repr, args)
                loss = (loss_01 + loss_02) / 2
                acc = (acc_01 + acc_02) / 2
            
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            description_repr, structure_repr = model(text_embeddings, structure_embeddings)
            loss_01, acc_01 = contrastive_loss(description_repr, structure_repr, args)
            loss_02, acc_02 = contrastive_loss(structure_repr, description_repr, args)
            loss = (loss_01 + loss_02) / 2
            acc = (acc_01 + acc_02) / 2
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        accum_loss += loss.item()
        accum_acc += acc
        
        if args.verbose and batch_idx % 100 == 0:
            print(f"Loss: {loss.item():.4f} (Text: {loss_01:.4f}, Struct: {loss_02:.4f}), Acc: {acc:.4f}")
    
    return accum_loss / len(dataloader), accum_acc / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description='Train CLAP model')
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--SSL_emb_dim", type=int, default=256)
    parser.add_argument("--text_dim", type=int, default=768)
    parser.add_argument("--structure_dim", type=int, default=768)
    parser.add_argument("--protein_lr", type=float, default=1e-5)
    parser.add_argument("--protein_lr_scale", type=float, default=1e-1)
    parser.add_argument("--text_lr", type=float, default=1e-5)
    parser.add_argument("--text_lr_scale", type=float, default=1e-1)
    parser.add_argument("--CL_neg_samples", type=int, default=1)
    parser.add_argument("--CL_loss", type=str, default="EBM_NCE", choices=["EBM_NCE", "InfoNCE"])
    parser.add_argument("--T", type=float, default=0.1)
    parser.add_argument("--decay", type=float, default=0)

    parser.add_argument("--normalize", dest="normalize", action="store_true")
    parser.add_argument("--no_normalize", dest="normalize", action="store_false")
    parser.set_defaults(normalize=False)

    parser.add_argument("--verbose", dest="verbose", action="store_true")
    parser.set_defaults(verbose=False)
    
    parser.add_argument("--use_AMP", dest="use_AMP", action="store_true")
    parser.add_argument("--no_AMP", dest="use_AMP", action="store_false")
    parser.set_defaults(use_AMP=True)

    parser.add_argument("--output_model_dir", type=str, default=None)
    parser.add_argument("--text_embeddings_path", type=str, required=True, help="Path to text embeddings file")
    parser.add_argument("--structure_embeddings_path", type=str, required=True, help="Path to structure embeddings file")
    parser.add_argument("--text2latent_checkpoint", type=str, default=None, help="Optional checkpoint for text2latent")
    parser.add_argument("--structure2latent_checkpoint", type=str, default=None, help="Optional checkpoint for structure2latent")

    args = parser.parse_args()
    print("Arguments:", args)

    # Set random seeds
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize projection layers
    text2latent = nn.Linear(args.text_dim, args.SSL_emb_dim)
    structure2latent = nn.Linear(args.structure_dim, args.SSL_emb_dim)
    
    # Load checkpoints if provided
    if args.text2latent_checkpoint:
        text2latent.load_state_dict(torch.load(args.text2latent_checkpoint, map_location=device))
        print("Loaded text2latent checkpoint")
    
    if args.structure2latent_checkpoint:
        structure2latent.load_state_dict(torch.load(args.structure2latent_checkpoint, map_location=device))
        print("Loaded structure2latent checkpoint")
    
    text2latent.to(device)
    structure2latent.to(device)

    # Create model
    model = ProteinTextModel(text2latent, structure2latent)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
        args.batch_size = args.batch_size * torch.cuda.device_count()
        print(f"Batch size adjusted to {args.batch_size}")
    
    model.to(device)

    # Setup optimizer
    model_param_group = [
        {"params": text2latent.parameters(), "lr": args.text_lr * args.text_lr_scale},
        {"params": structure2latent.parameters(), "lr": args.protein_lr * args.protein_lr_scale},
    ]
    optimizer = optim.Adam(model_param_group, weight_decay=args.decay)
    optimal_loss = 1e10

    # Create dataset and dataloader
    dataset = EmbeddingsDataset(
        text_embeddings_path=args.text_embeddings_path,
        structure_embeddings_path=args.structure_embeddings_path
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}")
        start_time = time.time()
        avg_loss, avg_acc = train_epoch(model, dataloader, optimizer, device, args, use_amp=args.use_AMP)
        elapsed_time = time.time() - start_time
        
        print(f"Loss: {avg_loss:.5f}\tAcc: {avg_acc:.5f}\tTime: {elapsed_time:.5f}")
        
        # Save model if best
        if avg_loss < optimal_loss:
            optimal_loss = avg_loss
            if args.output_model_dir:
                os.makedirs(args.output_model_dir, exist_ok=True)
                text_path = os.path.join(args.output_model_dir, "text2latent_model.pth")
                struct_path = os.path.join(args.output_model_dir, "structure2latent_model.pth")
                torch.save(text2latent.state_dict(), text_path)
                torch.save(structure2latent.state_dict(), struct_path)
                print(f"Saved best model with loss: {optimal_loss:.5f}")


if __name__ == "__main__":
    main()
