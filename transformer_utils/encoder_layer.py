import torch.nn as nn
from .attention import MultiHeadSelfAttention
from .feed_forward import FeedForward

class EncoderLayer(nn.Module):
  def __init__(self,embed_dim,num_heads):
    super().__init__()
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.layer_norm_1 = nn.LayerNorm(embed_dim)
    self.layer_norm_2 = nn.LayerNorm(embed_dim)
    self.multi_head_attention = MultiHeadSelfAttention(embed_dim,num_heads)
    self.feed_forward = FeedForward(embed_dim)

  def forward(self, x,mask=None):
      # Multi-head self-attention + residual + layer norm
      attn_out = self.multi_head_attention(x, x, x,mask=mask)
      x = self.layer_norm_1(x + attn_out)

      # Feedforward + residual + layer norm
      ff_out = self.feed_forward(x)
      x = self.layer_norm_2(x + ff_out)

      return x
