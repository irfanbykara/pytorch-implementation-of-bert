import torch
import torch.nn as nn
import math


class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size, hidden_size, max_len, type_vocab_size):
        super(BertEmbeddings, self).__init__()
        self.token_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.type_embeddings  = nn.Embedding(type_vocab_size, hidden_size)   # segment ids
        self.pos_embeddings   = SinusoidalPositionalEmbedding(max_len, hidden_size)           # or use sinusoidal
        self.layernorm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, input_ids, token_type_ids):
        B, L = input_ids.size()

        token_embeddings = self.token_embeddings(input_ids)         # (B, L, D)
        print(token_embeddings.shape)
        type_embeddings = self.type_embeddings(token_type_ids)    # (B, L, D)
        position_embeddings = self.pos_embeddings(L).unsqueeze(0) # (L, D) -> broadcast
        print(position_embeddings.shape)
        bert_embeddings = token_embeddings + type_embeddings + position_embeddings
        print(bert_embeddings.shape)
        bert_embeddings = self.layernorm(bert_embeddings)
        bert_embeddings = self.dropout(bert_embeddings)
        return bert_embeddings                                 # (B, L, D)

class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, max_len, hidden_size):
        super(SinusoidalPositionalEmbedding, self).__init__()
        self.max_len = max_len
        self.hidden_size = hidden_size
        # Precompute the positional encodings
        pe = torch.zeros(max_len, hidden_size)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * (-math.log(10000.0) / hidden_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # (max_len, hidden_size)

    def forward(self, seq_length):
        # Returns (seq_length, hidden_size)
        return self.pe[:seq_length]


def test_embeddings():
    vocab_size = 100
    hidden_size = 16
    max_len = 20
    type_vocab_size = 2
    batch_size = 2
    seq_length = 10

    # Create dummy input
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
    token_type_ids = torch.randint(0, type_vocab_size, (batch_size, seq_length))

    # Instantiate BertEmbeddings
    embeddings = BertEmbeddings(vocab_size, hidden_size, max_len, type_vocab_size)

    # Forward pass
    output = embeddings.forward(input_ids, token_type_ids)

    print("Input IDs shape:", input_ids.shape)
    print("Token Type IDs shape:", token_type_ids.shape)
    print("Output Embeddings shape:", output.shape)
    assert output.shape == (batch_size, seq_length, hidden_size), "Output shape mismatch"
    print("Test passed.")

if __name__ == "__main__":
    test_embeddings()
