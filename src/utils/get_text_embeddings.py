import torch
from transformers import AutoModel, AutoTokenizer
from typing import List, Union


def get_text_embeddings(text_descriptions: Union[str, List[str]],
                       device=None,
                       model_name="habdine/Prot2Text-Base-v1-1"):
    """Get text embeddings from protein descriptions (single string or list)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model = model.to(device)

    if isinstance(text_descriptions, str):
        text_descriptions = [text_descriptions]
        single_input = True
    else:
        single_input = False

    inputs = tokenizer(text_descriptions, padding=True, truncation=True,
                       max_length=512, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        if hasattr(outputs, 'last_hidden_state'):
            embeddings = outputs.last_hidden_state[:, 0, :]
        else:
            embeddings = outputs.pooler_output

    if single_input:
        return embeddings.squeeze(0).cpu()
    return embeddings.cpu()


def batch_get_text_embeddings(text_descriptions: List[str],
                             device=None,
                             batch_size=32,
                             model_name="habdine/Prot2Text-Base-v1-1"):
    """Batch version: list of strings -> (N, embedding_dim) tensor."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_embeddings = []
    for i in range(0, len(text_descriptions), batch_size):
        batch_texts = text_descriptions[i:i + batch_size]
        all_embeddings.append(get_text_embeddings(batch_texts, device, model_name))
    return torch.cat(all_embeddings, dim=0)
