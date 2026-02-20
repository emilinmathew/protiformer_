import torch
import torch.nn as nn


class ProteinTextModel(nn.Module):
    def __init__(self, text2latent, structure2latent):
        super(ProteinTextModel, self).__init__()
        self.text2latent = text2latent
        self.structure2latent = structure2latent

    def forward(self, text_emb, struct_emb):
        description_repr = self.text2latent(text_emb)
        structure_repr = self.structure2latent(struct_emb)
        return description_repr, structure_repr
