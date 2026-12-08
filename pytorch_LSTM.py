"""Model 2: LSTM language model (nn.LSTM). Next-word prediction.
   Updates: Added Interface used by experiment.py: sample_token, init_state, iter_chunks, step, sent_step, generate
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared_data import PAD_IDX


def sample_token(logits, temperature=1.0, greedy=False, top_k=0):
    """Pick one token id from a (V,) logits vector."""
    if greedy:
        return int(logits.argmax(-1))
    logits = logits / max(temperature, 1e-6)
    if top_k and top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return int(torch.multinomial(F.softmax(logits, -1), 1))


class LSTMModel(nn.Module):
    #### Taken from DAN / LSTM Homework + creativity

    def __init__(self, nwords, embed_size=256, hidden_size=256, layers=1, dropout=0.3, bptt=32):
        super().__init__()
        self.nwords = nwords # nwords = vocab size
        self.bptt = bptt # new tokens per training step
        self.embedding = nn.Embedding(nwords, embed_size, padding_idx=PAD_IDX)  # word index -> vector
        self.embedding_dropout = nn.Dropout(p=dropout) # dropout regularizer
        self.rnn = nn.LSTM(embed_size, hidden_size, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0) # takes word embeddings as input and outputs hidden states of size hidden_size
        self.rnn_dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, nwords) # logits (unnormalized probabilities) over the entire vocabulary for predicting the next word

    def forward(self, x, hidden=None):
        x = self.embedding_dropout(self.embedding(x)) # convert word indices in x into embeddings and store results in x
        x, hidden = self.rnn(x, hidden) # hidden = (h_n, c_n)
        logits = self.fc(self.rnn_dropout(x)) # Pass the RNN's outputs through the fully connected layer to get the prediction for the next words.
        return logits, hidden

    # interface used by experiment.py
    def init_state(self, B, device):
        return None

    def iter_chunks(self, data):
        """Stream mode: cut the (B, L) stream into chunks of bptt new tokens."""
        for c in range(0, data.size(1) - 1, self.bptt):  # last chunk may be shorter: every target is scored
            yield c, data[:, c:c + self.bptt + 1]

    def step(self, chunk, state, first):
        """Truncated BPTT: hidden state is carried to the next chunk but detached."""
        logits, h = self(chunk[:, :-1], state)
        h = tuple(t.detach() for t in h) if isinstance(h, tuple) else h.detach()
        return logits, chunk[:, 1:], h

    def sent_step(self, batch):
        """Sentence mode: fresh state per batch. Padding sits at the end, so real positions never see it."""
        logits, _ = self(batch[:, :-1])
        return logits, batch[:, 1:], torch.arange(batch.size(1) - 1, device=batch.device)

    @torch.no_grad()
    def generate(self, prompt, n_new, temperature=1.0, greedy=False, top_k=0, stop_id=None):
        dev = next(self.parameters()).device
        logits, h = self(torch.tensor([prompt], device=dev))
        ids = list(prompt)
        for _ in range(n_new):
            ids.append(sample_token(logits[0, -1], temperature, greedy, top_k))
            if ids[-1] == stop_id:
                break
            logits, h = self(torch.tensor([[ids[-1]]], device=dev), h)
        return ids
