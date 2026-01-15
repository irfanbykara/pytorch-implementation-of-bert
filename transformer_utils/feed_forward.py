import torch.nn as nn

class FeedForward(nn.Module):
  def __init__(self,embed_dim):
    super(FeedForward,self).__init__()
    self.feed_forward = nn.Sequential(
        nn.Linear(embed_dim, embed_dim*4),
        nn.GELU(), # Different than the original transformer which uses ReLU
        nn.Linear(embed_dim*4, embed_dim),
        nn.Dropout(p=0.1) # Different than the original transformer which doesnt use  Dropout here
    )

  def forward(self,x):
    return self.feed_forward(x)
