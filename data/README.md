# Data Directory

This directory holds data files for Protiformer. Large files are **not** committed to the repo (see `.gitignore`).

## Data Locations (Original Project)

Data lives in the main CS224N Project folder:

| File | Location | Size | Purpose |
|------|----------|------|---------|
| **Embeddings** | | | |
| `ordered_text_embeddings.pt` | `clap/` | ~4 MB | Aligned text embeddings for CLAP |
| `ordered_structure_embeddings.pt` | `clap/` | ~12 MB | Aligned structure embeddings for CLAP |
| `text_embeddings_v2.pt` | `clap/` | ~153 MB | Full text embeddings |
| `structure_embeddings.pt` | `clap/` | ~167 MB | Full structure embeddings |
| `projected_text.pt` / `projected_struct.pt` | `clap/` | ~25 MB each | EBM-projected embeddings |
| **Decoder Dataset** | | | |
| `pdb_text_embeddings_with_graphs_500.pt` | project root | ~808 MB | Decoder training data |
| `pdb_text_embeddings_with_graphs.pt` | project root | ~230 MB | Smaller decoder dataset |
| **Models** | | | |
| `best_model.pth` | project root | ~3 MB | CLAP projection head |
| `best_projection_layer.pth` | project root | ~772 KB | EBM projection layer |
| `best_protein_decoder.pth` | project root | ~422 MB | Trained decoder |

## How to Use

### Option 1: Copy from original project

```bash
# From the protiformer-submission directory:
cp ../clap/ordered_text_embeddings.pt data/
cp ../clap/ordered_structure_embeddings.pt data/
cp ../best_model.pth data/
```

### Option 2: Symlink (keeps one copy)

```bash
# From protiformer-submission directory:
ln -s ../clap/ordered_text_embeddings.pt data/
ln -s ../clap/ordered_structure_embeddings.pt data/
```

### Option 3: Generate from scratch

Use the utility scripts to generate embeddings from PDB files and text descriptions:

```python
from src.utils import get_structure_embeddings, get_text_embeddings
# See README.md for full pipeline
```

## Expected Paths for Scripts

When running training scripts, use paths relative to the project root:

- CLAP: `--text_embeddings_path data/ordered_text_embeddings.pt --structure_embeddings_path data/ordered_structure_embeddings.pt`
- Decoder: `--dataset_path data/pdb_text_embeddings_with_graphs_500.pt`
