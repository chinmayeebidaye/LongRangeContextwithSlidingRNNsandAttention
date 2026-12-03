import torch
import torch.nn as nn
import numpy as np

from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F

from data_handlers import *
from data_handlers import PAD_IDX

class LSTMModel(nn.Module):
    #### Taken from DAN / LSTM Homework + creativity


    def __init__(self, nwords, embed_size, hidden_size, device, layers=1):  # nwords = vocab size
        super(LSTMModel, self).__init__()
        self.device = device
        self.nwords = nwords
        self.embedding = nn.Embedding(nwords, embed_size, padding_idx=PAD_IDX)  # embedding layer to convert word indices into embeddings of size embed_size
        self.embedding_dropout = nn.Dropout(p=0.5) # dropout regularizer
        self.rnn = nn.LSTM(embed_size, hidden_size, num_layers=layers, batch_first=True)  # takes word embeddings as input and outputs hidden states of size hidden_size
        self.rnn_dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(hidden_size, nwords)  # logits (unnormalized probabilities) over the entire vocabulary for predicting the next word

    def forward(self, x, hidden=None):
        x = self.embedding(x)  # convert word indices in x into embeddings and store results in x
        x = self.embedding_dropout(x) # dropout
        x, hidden = self.rnn(x, hidden)  # x is the sequence of outputs, h a tuple (h_n, c_n) representing the final hidden and cell state
        x = self.rnn_dropout(x)
        logits = self.fc(x)  # Pass the RNN's outputs through the fully connected layer to get the prediction for the next words.
        return logits, hidden
