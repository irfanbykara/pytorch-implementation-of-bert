import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import random
from bert import BERT
from mlm_head import MLMHead

# --------------------------
# 1. Dataset + Tokenization
# --------------------------
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
train_texts = [t for t in dataset["train"]["text"] if len(t.strip()) > 0]

# Build tiny vocab for demonstration
special_tokens = ["[PAD]", "[MASK]"]
words = set()
for text in train_texts:
    for w in text.strip().split():
        words.add(w.lower())
words = list(words)
vocab = {w: i+len(special_tokens) for i, w in enumerate(words)}
vocab["[PAD]"] = 0
vocab["[MASK]"] = 1
inv_vocab = {i:w for w,i in vocab.items()}
vocab_size = len(vocab)

max_len = 32  # short sequences for toy run

# Dataset class
class MLMDataset(Dataset):
    def __init__(self, texts, vocab, max_len, mask_prob=0.15):
        self.texts = texts
        self.vocab = vocab
        self.inv_vocab = {i:w for w,i in vocab.items()}
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.pad_id = vocab["[PAD]"]
        self.mask_id = vocab["[MASK]"]
        
        # Convert texts to token IDs
        self.examples = []
        for text in texts:
            token_ids = [vocab.get(w.lower(), self.mask_id) for w in text.strip().split()]
            if len(token_ids) == 0:
                continue
            if len(token_ids) > max_len:
                token_ids = token_ids[:max_len]
            else:
                token_ids += [self.pad_id]*(max_len - len(token_ids))
            self.examples.append(token_ids)
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        ids = torch.tensor(self.examples[idx])
        labels = ids.clone()
        # MLM: randomly mask
        for i in range(len(ids)):
            if ids[i] != self.pad_id and random.random() < self.mask_prob:
                ids[i] = self.mask_id
            else:
                labels[i] = -100  # ignore for loss
        attention_mask = (ids != self.pad_id).long()
        token_type_ids = torch.zeros_like(ids)
        return ids, token_type_ids, attention_mask, labels

train_dataset = MLMDataset(train_texts, vocab, max_len)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)


# --------------------------
# 4. Training
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hidden_size = 128
num_heads = 4
num_layers = 2
type_vocab_size = 2

bert = BERT(vocab_size, hidden_size, max_len, type_vocab_size, num_layers, num_heads).to(device)
mlm_head = MLMHead(hidden_size, vocab_size).to(device)
optimizer = torch.optim.Adam(list(bert.parameters()) + list(mlm_head.parameters()), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

epochs = 5
for epoch in range(epochs):
    bert.train()
    total_loss = 0
    for input_ids, token_type_ids, attention_mask, labels in train_loader:
        input_ids = input_ids.to(device)
        token_type_ids = token_type_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        hidden = bert(input_ids, token_type_ids, attention_mask)
        logits = mlm_head(hidden)
        loss = loss_fn(logits.view(-1,vocab_size), labels.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")
