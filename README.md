# Protiformer: Natural Language-Guided Protein Engineering Tool

Protiformer is a deep learning framework for natural language-guided protein engineering. It combines contrastive learning (CLAP) and graph neural networks to enable protein design based on text descriptions.

## Features

- **CLAP (Contrastive Language Protein Alignment)**: Learns joint embeddings of protein structures and text descriptions
- **Protein Edit Decoder**: Graph neural network decoder that generates modified protein structures based on natural language instructions
- **End-to-End Pipeline**: From PDB files and text descriptions to modified protein structures

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd protiformer-submission
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install PyTorch Geometric (if needed):
```bash
pip install torch-geometric
```

## Project Structure

![Model Architecture](assets/model_architecture.png)

```
protiformer-submission/
├── src/
│   ├── models/
│   │   ├── clap.py              # CLAP model and training
│   │   ├── decoder.py            # ProteinEditDecoder
│   │   └── protein_text_model.py # Protein-text projection model
│   ├── training/
│   │   └── train_decoder.py      # Decoder training script
│   ├── evaluation/
│   │   └── downstream_ebm.py    # EBM evaluation
│   └── utils/
│       ├── get_struct_embeddings.py  # Structure embedding generation
│       ├── get_text_embeddings.py    # Text embedding generation
│       └── combine_embeddings.py     # Embedding combination utilities
├── examples/
│   └── example_usage.py         # Usage examples
├── requirements.txt
├── README.md
└── .gitignore
```

## Quick Start

### 1. Generate Embeddings

```python
from src.utils import get_structure_embeddings, get_text_embeddings

# Generate structure embeddings from PDB file
struct_emb = get_structure_embeddings("protein.pdb")

# Generate text embeddings from description
text_emb = get_text_embeddings("This protein functions as an enzyme")
```

### 2. Train CLAP Model

```bash
python -m src.models.clap \
    --text_embeddings_path data/text_embeddings.pt \
    --structure_embeddings_path data/structure_embeddings.pt \
    --output_model_dir checkpoints/clap \
    --epochs 32 \
    --batch_size 5
```

### 3. Train Decoder

```bash
python src/training/train_decoder.py \
    --dataset_path data/dataset.pt \
    --output_dir checkpoints/decoder \
    --epochs 10 \
    --batch_size 2
```

### 4. Use Decoder for Inference

```python
from src.models import ProteinEditDecoder
import torch

# Load model
model = ProteinEditDecoder(
    structure_emb_dim=768,
    text_emb_dim=128,
    hidden_dim=256
)
model.load_state_dict(torch.load("checkpoints/decoder/best_model.pth"))

# Prepare inputs
structure_emb = torch.randn(1, 100, 768)  # (batch, nodes, dim)
text_emb = torch.randn(1, 128)
node_features = torch.randn(1, 100, 50)
edge_index = torch.randint(0, 100, (1, 2, 200))
edit_instruction = "Increase alpha helices"

# Generate modified structure
coords, aa_probs = model(
    structure_emb, text_emb, node_features, edge_index,
    [edit_instruction]
)
```

## Model Architecture

### CLAP Model

The CLAP model learns to align protein structures and text descriptions in a shared embedding space using contrastive learning:

- **Text Encoder**: Projects text embeddings to latent space
- **Structure Encoder**: Projects structure embeddings to latent space
- **Contrastive Loss**: EBM-NCE or InfoNCE loss for alignment

### Protein Edit Decoder

The decoder uses graph neural networks to generate modified protein structures:

- **Edit Instruction Encoder**: SciBERT-based encoder for natural language instructions
- **Graph Neural Network**: Edit-aware GAT layers that incorporate edit instructions
- **Cross-Attention**: Attention mechanism between structure and text features
- **Output Heads**: Coordinate prediction (3D) and amino acid sequence prediction (20 classes)

## Data Format

### Structure Embeddings

Structure embeddings should be generated from PDB files using the Prot2Text model:
- Shape: `(num_nodes, embedding_dim)` for single protein
- Format: PyTorch tensor

### Text Embeddings

Text embeddings should be generated from protein descriptions:
- Shape: `(embedding_dim,)` for single description
- Format: PyTorch tensor

### Dataset Format

For decoder training, use a dictionary format:
```python
{
    "pdb_key": {
        "graph_data": {
            "node_embeddings": tensor,  # (num_nodes, struct_dim)
            "node_features": tensor,    # (num_nodes, feature_dim)
            "edge_index": tensor        # (2, num_edges)
        },
        "text_embedding": tensor       # (text_dim,)
    }
}
```

## Training

### CLAP Training

Train the CLAP model to learn aligned embeddings:

```bash
python -m src.models.clap \
    --text_embeddings_path data/text_embeddings.pt \
    --structure_embeddings_path data/structure_embeddings.pt \
    --SSL_emb_dim 256 \
    --CL_loss EBM_NCE \
    --T 0.1 \
    --epochs 32 \
    --batch_size 5 \
    --output_model_dir checkpoints/clap
```

### Decoder Training

Train the decoder to generate modified structures:

```bash
python src/training/train_decoder.py \
    --dataset_path data/dataset.pt \
    --epochs 10 \
    --batch_size 2 \
    --lr 1e-4 \
    --output_dir checkpoints/decoder
```

## Evaluation

Evaluate embeddings using EBM projection:

```python
from src.evaluation import evaluate_ebm

projected_text, projected_struct = evaluate_ebm(
    model_path="checkpoints/ebm/model.pth",
    text_embeddings_path="data/text_embeddings.pt",
    structure_embeddings_path="data/structure_embeddings.pt"
)
```

## Dependencies

- **PyTorch**: Deep learning framework
- **PyTorch Geometric**: Graph neural network operations
- **Transformers**: Pre-trained language models (SciBERT, Prot2Text)
- **Graphein**: Protein graph construction
- **scikit-learn**: Data processing and evaluation

## Citation

If you use Protiformer in your research, please cite:

```bibtex
@software{protiformer,
  title={Protiformer: Natural Language-Guided Protein Engineering Tool},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/protiformer}
}
```

## License

[Specify your license here]

## Contact

For questions or issues, please open an issue on GitHub or contact [your email].

## Acknowledgments

- Prot2Text model: [habdine/Prot2Text-Base-v1-1](https://huggingface.co/habdine/Prot2Text-Base-v1-1)
- SciBERT: [allenai/scibert_scivocab_uncased](https://huggingface.co/allenai/scibert_scivocab_uncased)
- Graphein: Protein graph construction library
