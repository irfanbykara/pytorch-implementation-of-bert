from .encoder_layer import EncoderLayer
import torch.nn as nn

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)  # optional, used in original paper

    def forward(self, x,mask=None):
        for layer in self.layers:
            x = layer(x,mask)
        x = self.final_norm(x)
        return x
