# BERT Implementation from Scratch

A clean, educational implementation of BERT (Bidirectional Encoder Representations from Transformers) using PyTorch. This project implements the core BERT architecture including embeddings, transformer encoder layers, and masked language modeling (MLM) training.

## Features

- **Complete BERT Architecture**: Token embeddings, positional embeddings, segment embeddings
- **Transformer Encoder**: Multi-head self-attention with feed-forward networks
- **Masked Language Modeling (MLM)**: Pre-training task implementation
- **Modular Design**: Clean, well-organized code structure
- **Training Script**: Ready-to-use training pipeline with WikiText dataset

## Project Structure

```
bert_implementation/
├── bert.py                    # Main BERT model
├── embeddings.py              # Token, positional, and segment embeddings
├── mlm_head.py                # Masked Language Modeling head
├── train.py                   # Training script
├── transformer_utils/
│   ├── attention.py           # Multi-head self-attention
│   ├── encoder_layer.py       # Transformer encoder layer
│   ├── feed_forward.py        # Feed-forward network
│   └── transformer_encoder.py # Encoder stack
└── bert_notebook.ipynb        # Jupyter notebook for exploration
```

## Requirements

- Python 3.7+
- PyTorch
- datasets (Hugging Face)

Install dependencies:
```bash
pip install torch datasets
```

## Usage

### Training

Train the BERT model on WikiText dataset:

```bash
python train.py
```

The training script will:
1. Load WikiText-2 dataset
2. Build vocabulary from the training data
3. Create masked language modeling dataset
4. Train BERT with configurable hyperparameters

### Model Configuration

You can modify the model architecture in `train.py`:

```python
hidden_size = 128      # Hidden dimension
num_heads = 4          # Number of attention heads
num_layers = 2         # Number of transformer layers
max_len = 32           # Maximum sequence length
batch_size = 8         # Training batch size
epochs = 5             # Number of training epochs
```

### Testing

Test the BERT model architecture:

```bash
python bert.py
```

## Model Architecture

### Components

1. **BertEmbeddings**: Combines token, positional, and segment embeddings
2. **TransformerEncoder**: Stack of transformer encoder layers with multi-head attention
3. **MLMHead**: Prediction head for masked language modeling

### Forward Pass

```python
from bert import BERT
from mlm_head import MLMHead

# Initialize model
bert = BERT(vocab_size, hidden_size, max_len, type_vocab_size, num_layers, num_heads)
mlm_head = MLMHead(hidden_size, vocab_size)

# Forward pass
hidden_states = bert(input_ids, token_type_ids, attention_mask)
logits = mlm_head(hidden_states)
```

## Implementation Details

- **Positional Embeddings**: Sinusoidal positional encodings
- **Attention Mechanism**: Scaled dot-product multi-head attention
- **Normalization**: Layer normalization after each sub-layer
- **Activation**: GELU activation in feed-forward networks

## License

This is an educational implementation. Feel free to use and modify for learning purposes.

## References

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
