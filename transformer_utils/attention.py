import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Learnable linear projections for Q, K, V
        self.Q = nn.Linear(embed_dim, embed_dim)
        self.K = nn.Linear(embed_dim, embed_dim)
        self.V = nn.Linear(embed_dim, embed_dim)

        # Final linear layer after concatenation
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(p=0.1)

    def scaled_dot_product_attention(self, query, key, value, mask=None):
        # query, key, value: (batch, heads, seq_len, head_dim)
        scores = torch.matmul(query, key.transpose(-2, -1))  # (B, H, L, L)
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            # mask: (B, L) -> (B, 1, 1, L)
            mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        print(f"Shape of the attention weights is {attn_weights.shape}")
        # print(f"Shape of attention matrix is: {attn_weights.shape}")
        output = torch.matmul(attn_weights, value)  # (B, H, L, D) ### D is head dimension!!!
        print(f"Shape of the scaled_dot_product_attention is {output.shape}")

        return output

    def forward(self, query, key, value, mask=None):
        B = query.size(0)
        L_q = query.size(1)
        L_kv = key.size(1)

        Q = self.Q(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.K(key).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.V(value).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        print(f"Shape of the QUERY is : {Q.shape}")
        print(f"Shape of the KEY is : {K.shape}")
        print(f"Shape of the VALUE is : {V.shape}")

        # Apply scaled dot-product attention
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)  # (B, H, L, D)

        # Concatenate heads: (B, L, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L_q, self.embed_dim)
        print(f"SHAPEEEEE of the attention output is {attn_output.shape}")
        # Final output projection
        output = self.output_proj(attn_output)

        return output
