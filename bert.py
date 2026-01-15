from embeddings import BertEmbeddings
import torch.nn as nn
from transformer_utils.transformer_encoder import TransformerEncoder
from mlm_head import MLMHead
class BERT(nn.Module):

    def __init__(self, vocab_size, hidden_size, max_len, type_vocab_size, num_layers, num_heads):
        super(BERT, self).__init__()
        self.vocab_size=vocab_size
        self.hidden_size=hidden_size
        self.max_len=max_len
        self.type_vocab_size=type_vocab_size
        self.num_layers=num_layers
        self.num_heads=num_heads
        
        self.embeddings= BertEmbeddings(vocab_size, hidden_size, max_len, type_vocab_size)        # token embeddings + token type embeddings + positional embeddings
        self.encoder_stack=TransformerEncoder(hidden_size, num_heads, num_layers)
        self.mlm_head=MLMHead(hidden_size, vocab_size)
        # self.mlm_head=MLM_head(hidden_size)
        # self.nsp_head=NSP_head(hidden_size)


    def forward(self,input_ids, token_type_ids, attention_mask, output_hidden_states=False):
        embeddings = self.embeddings(input_ids, token_type_ids)               # (B, L, D)
        encoder_output = self.encoder_stack(embeddings, attention_mask) 
        # Return encoder_output (hidden states) instead of mlm_logits
        # This allows flexibility to use different heads in training
        return encoder_output  # (B, L, D)
               # (B, L, D)
       # mlm_logits = MLM_head(encoder_output)                            # (B, L, V)
       # nsp_logits = NSP_head(encoder_output[:,0,:])                    # (B, 2) if using NSP
        #return { "last_hidden": encoder_output, "mlm_logits": mlm_logits, "nsp_logits": nsp_logits }


import torch
from embeddings import BertEmbeddings
from transformer_utils.transformer_encoder import TransformerEncoder
   # assuming your class is in model.py

def test_bert():
    # Config
    vocab_size = 1000
    hidden_size = 32
    max_len = 20
    type_vocab_size = 2
    num_layers = 2
    num_heads = 4
    batch_size = 2
    seq_len = 10

    # Dummy input
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, type_vocab_size, (batch_size, seq_len))
    # mask: 1 for real tokens, 0 for pad
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    # Instantiate model
    model = BERT(vocab_size, hidden_size, max_len, type_vocab_size, num_layers, num_heads)

    # Forward pass
    output = model(input_ids, token_type_ids, attention_mask)

    print("Input IDs shape:", input_ids.shape)
    print("Token Type IDs shape:", token_type_ids.shape)
    print("Attention Mask shape:", attention_mask.shape)
    print("Output shape:", output.shape)   # should be (B, L, D)

if __name__ == "__main__":
    test_bert()
