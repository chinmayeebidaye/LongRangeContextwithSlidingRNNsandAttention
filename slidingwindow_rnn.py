"""
Long-range Context with a Sliding Window RNN  

Overlapping windows, each run from a zero hidden state; the final hidden state of each
window is its summary; the current hidden state attends over summaries of earlier,
finished windows to help predict the next word.

"""
import argparse
import json
import math
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Data: NLTK Gutenberg, per-book contiguous 80/10/10 split, vocab from train only
def load_gutenberg(max_vocab=20000):
    import nltk
    for pkg in ("gutenberg", "punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)
    from nltk.corpus import gutenberg

    train, val, test = [], [], []
    for fid in gutenberg.fileids():
        sents = [[w.lower() for w in s] + ["<eos>"] for s in gutenberg.sents(fid)]
        a, b = int(0.8 * len(sents)), int(0.9 * len(sents))
        train += [w for s in sents[:a] for w in s]
        val += [w for s in sents[a:b] for w in s]
        test += [w for s in sents[b:] for w in s]

    counts = Counter(train)
    itos = ["<unk>"] + [w for w, _ in counts.most_common(max_vocab - 1) if w != "<unk>"]
    stoi = {w: i for i, w in enumerate(itos)}
    enc = lambda toks: torch.tensor([stoi.get(w, 0) for w in toks], dtype=torch.long)
    return enc(train), enc(val), enc(test), itos


def batchify(ids, batch_size):
    """One long stream -> batch_size parallel contiguous streams, shape (B, L)."""
    n = ids.numel() // batch_size
    return ids[: n * batch_size].view(batch_size, n)


# RNN cells. Interface: forward(x (N,T,E), h (N,H)) -> (outputs (N,T,H), last h (N,H))
class ScratchRNN(nn.Module):
    def __init__(self, inp, hid):
        super().__init__()
        k = 1.0 / math.sqrt(hid)
        self.W_x = nn.Parameter(torch.empty(inp, hid).uniform_(-k, k))
        self.W_h = nn.Parameter(torch.empty(hid, hid).uniform_(-k, k))
        self.b = nn.Parameter(torch.zeros(hid))

    def forward(self, x, h):
        xw = x @ self.W_x + self.b # input part for all time steps at once
        outs = []
        for t in range(x.size(1)):
            h = torch.tanh(xw[:, t] + h @ self.W_h)
            outs.append(h)
        return torch.stack(outs, 1), h


class TorchRNN(nn.Module):

    def __init__(self, inp, hid):
        super().__init__()
        self.core = nn.RNN(inp, hid, batch_first=True)

    def forward(self, x, h):
        out, h = self.core(x, h.unsqueeze(0))
        return out, h.squeeze(0)


def sample(logits, temperature=1.0, greedy=False):
    if greedy:
        return int(logits.argmax(-1))
    return int(torch.multinomial(F.softmax(logits / temperature, -1), 1))


# Sliding-window RNN with attention over window summaries
class SlidingWindowRNN(nn.Module):
    """
    Windows have n tokens and start every `stride = n - overlap` tokens.
    Each window runs the RNN from a ZERO hidden state, so all windows in a chunk are
    independent and are processed in parallel as one big batch.
    The last hidden state of a window is its summary.
    At each position, the current hidden state scores all summaries of windows that
    have already finished (softmax -> weights summing to 1 -> weighted sum), and
    [hidden state, weighted sum] together predict the next token.

    Every token is predicted exactly once: window k predicts the positions that the
    previous window did not (the first `overlap` positions of a window are skipped,
    except for the very first window of a stream).

    A small memory of detached summaries from earlier chunks lets attention reach back
    past the current chunk. A learned "null" summary is always available so the softmax
    is never empty (e.g. at the start of the text).
    """

    def __init__(self, vocab, impl="scratch", emb=256, hid=256, n=32, overlap=3,
                 windows_per_chunk=4, mem_windows=32, dropout=0.3):
        super().__init__()
        assert 0 <= overlap < n
        self.n, self.overlap, self.stride = n, overlap, n - overlap
        self.W, self.mem_windows, self.hid = windows_per_chunk, mem_windows, hid
        self.emb = nn.Embedding(vocab, emb)
        self.drop = nn.Dropout(dropout)
        self.cell = TorchRNN(emb, hid) if impl == "torch" else ScratchRNN(emb, hid)
        self.null = nn.Parameter(torch.zeros(1, 1, hid))
        self.q_proj = nn.Linear(hid, hid, bias=False)
        self.k_proj = nn.Linear(hid, hid, bias=False)
        self.combine = nn.Linear(2 * hid, hid)
        self.out = nn.Linear(hid, vocab)
        self.span = (self.W - 1) * self.stride + n + 1 # tokens read per chunk (incl. final target)
        self.advance = self.W * self.stride # step between chunks

    def init_state(self, B, device):
        return torch.zeros(B, 0, self.hid, device=device)  # memory of past summaries

    # attention
    def _attend(self, h, bank, mask=None):
        scores = self.q_proj(h) @ self.k_proj(bank).transpose(1, 2) / math.sqrt(self.hid)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return F.softmax(scores, -1) @ bank

    def _mask(self, M, device):
        """(W*n, 1+M+W) bool. True = this position may look at this summary."""
        W, n, s = self.W, self.n, self.stride
        q = torch.arange(-M, W, device=device) # window ids, relative to chunk start
        end = q * s + n - 1 # index of the last token of each window
        k = torch.arange(W, device=device).repeat_interleave(n)
        p = k * s + torch.arange(n, device=device).repeat(W)  # position of each current token
        real = (end[None, :] <= p[:, None]) & (q[None, :] < k[:, None])  # finished AND earlier
        return torch.cat([torch.ones(W * n, 1, dtype=torch.bool, device=device), real], 1)

    # training / evaluation 
    def forward_chunk(self, chunk, memory, first=False):
        B, W, n, s, dev = chunk.size(0), self.W, self.n, self.stride, chunk.device
        x = chunk[:, :-1].unfold(1, n, s) # (B, W, n) inputs
        y = chunk[:, 1:].unfold(1, n, s) # (B, W, n) targets
        e = self.drop(self.emb(x)).reshape(B * W, n, -1)
        hs, last = self.cell(e, torch.zeros(B * W, self.hid, device=dev)) # every window from zero state
        hs = hs.reshape(B, W * n, self.hid)
        summ = last.reshape(B, W, self.hid) # one summary per window

        bank = torch.cat([self.null.expand(B, -1, -1), memory, summ], 1)
        ctx = self._attend(hs, bank, self._mask(memory.size(1), dev))
        z = torch.tanh(self.combine(torch.cat([hs, ctx], -1)))

        k = torch.arange(W, device=dev).repeat_interleave(n)
        i = torch.arange(n, device=dev).repeat(W)
        pred = i >= self.overlap
        if first:
            pred = pred | (k == 0)
        logits = self.out(self.drop(z[:, pred]))
        tgt = y.reshape(B, W * n)[:, pred]
        new_mem = torch.cat([memory, summ.detach()], 1)[:, -self.mem_windows:]
        return logits, tgt, (k * s + i)[pred], new_mem

    def loss(self, chunk, memory, first=False):
        logits, tgt, _, new_mem = self.forward_chunk(chunk, memory, first)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        return loss, tgt.numel(), new_mem

    # generation (recomputes windows each step: simple, not fast)
    @torch.no_grad()
    def next_logits(self, ids):
        dev, n, s, ov = next(self.parameters()).device, self.n, self.stride, self.overlap
        p = len(ids) - 1
        k = max(0, (p - ov) // s) # window that predicts position p
        x = torch.tensor([ids], device=dev)
        cur, _ = self.cell(self.emb(x[:, k * s:]), torch.zeros(1, self.hid, device=dev))
        bank = [self.null]
        if k > 0:
            starts = torch.arange(k, device=dev) * s
            idx = starts[:, None] + torch.arange(n, device=dev)[None, :]
            _, last = self.cell(self.emb(x[0][idx]), torch.zeros(k, self.hid, device=dev))
            bank.append(last[-(self.mem_windows + self.W):].unsqueeze(0))
        bank = torch.cat(bank, 1)
        h = cur[:, -1:]
        z = torch.tanh(self.combine(torch.cat([h, self._attend(h, bank)], -1)))
        return self.out(z)[0, 0]

    @torch.no_grad()
    def generate(self, prompt, n_new, temperature=1.0, greedy=False):
        ids = list(prompt)
        for _ in range(n_new):
            ids.append(sample(self.next_logits(ids), temperature, greedy))
        return ids


# Train / evaluate
def chunks(model, data):
    for c in range(0, data.size(1) - model.span + 1, model.advance):
        yield c, data[:, c:c + model.span]


def train_epoch(model, data, opt, clip):
    model.train()
    memory = model.init_state(data.size(0), data.device)
    tot, cnt, norms = 0.0, 0, []
    for c, chunk in chunks(model, data):
        loss_sum, n, memory = model.loss(chunk, memory, first=(c == 0))
        opt.zero_grad(set_to_none=True)
        (loss_sum / n).backward()
        norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip)))
        opt.step()
        tot += loss_sum.item()
        cnt += n
    return tot / cnt, float(np.mean(norms)), len(norms), cnt


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    memory = model.init_state(data.size(0), data.device)
    tot, cnt = 0.0, 0
    for c, chunk in chunks(model, data):
        loss_sum, n, memory = model.loss(chunk, memory, first=(c == 0))
        tot += loss_sum.item()
        cnt += n
    return tot / cnt # mean NLL per token; perplexity = exp of this


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Self-test: the model cannot see the future, predicts every token exactly once, and the scratch RNN cell matches nn.RNN.
def selftest():
    torch.manual_seed(0)
    V = 50
    for overlap in (0, 3, 8):
        m = SlidingWindowRNN(V, "scratch", emb=16, hid=16, n=16, overlap=overlap,
                             windows_per_chunk=4, mem_windows=8, dropout=0.0).eval()
        chunk = torch.randint(0, V, (2, m.span))
        mem = torch.randn(2, 5, 16)
        for first in (True, False):
            l1, _, pos, _ = m.forward_chunk(chunk, mem, first)
            exp = torch.arange(0 if first else overlap, m.span - 1)
            assert torch.equal(pos.sort().values, exp), "each token must be predicted exactly once"
            t = m.span // 2
            c2 = chunk.clone()
            c2[:, t:] = torch.randint(0, V, c2[:, t:].shape)
            l2, _, _, _ = m.forward_chunk(c2, mem, first)
            assert torch.allclose(l1[:, pos < t], l2[:, pos < t], atol=1e-5), "future leaked!"
            assert not torch.allclose(l1[:, pos >= t], l2[:, pos >= t]), "sanity: later positions should change"
    print("sliding-window model: causal, every token predicted once  OK")

    x = torch.randn(3, 7, 12)
    r, tr = ScratchRNN(12, 10), nn.RNN(12, 10, batch_first=True)
    with torch.no_grad():
        tr.weight_ih_l0.copy_(r.W_x.T); tr.weight_hh_l0.copy_(r.W_h.T)
        tr.bias_ih_l0.copy_(r.b); tr.bias_hh_l0.zero_()
    assert torch.allclose(r(x, torch.zeros(3, 10))[0], tr(x)[0], atol=1e-5)
    print("scratch RNN cell matches nn.RNN  OK")

    m = SlidingWindowRNN(V, "scratch", emb=16, hid=16, n=8, overlap=3, dropout=0.0).eval()
    print("generation smoke test:", m.generate([1, 2, 3], 30)[:10], "...  OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--impl", choices=["scratch", "torch"], default="scratch",
                    help="scratch = our own RNN cell, torch = nn.RNN")
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    # sliding window (ablation: n in {16,32,64}, overlap in {0,3,n//2})
    ap.add_argument("--n", type=int, default=32, help="window size in tokens")
    ap.add_argument("--overlap", type=int, default=3, help="tokens shared by consecutive windows")
    ap.add_argument("--win_per_chunk", type=int, default=4, help="windows processed per training step")
    ap.add_argument("--mem_windows", type=int, default=32, help="old summaries kept for attention")
    # training
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval_batch", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_vocab", type=int, default=20000)
    ap.add_argument("--target_ppl", type=float, default=None, help="record steps needed to reach this val ppl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="swrnn_results.json")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, val_ids, test_ids, itos = load_gutenberg(args.max_vocab)
    V = len(itos)
    print(f"vocab {V} | train {len(train_ids):,} val {len(val_ids):,} test {len(test_ids):,} tokens | {device}")
    train = batchify(train_ids, args.batch).to(device)
    val = batchify(val_ids, args.eval_batch).to(device)
    test = batchify(test_ids, args.eval_batch).to(device)

    runs = []
    for seed in args.seeds:
        set_seed(seed)
        model = SlidingWindowRNN(V, args.impl, args.emb, args.hid, args.n, args.overlap,
                                 args.win_per_chunk, args.mem_windows, args.dropout).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        best, best_sd, total_steps, steps_to_target, epoch_times, tok_per_sec, gnorms = math.inf, None, 0, None, [], [], []

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            tr_nll, gn, steps, ntok = train_epoch(model, train, opt, args.clip)
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            total_steps += steps
            epoch_times.append(dt); tok_per_sec.append(ntok / dt); gnorms.append(gn)
            val_nll = evaluate(model, val)
            val_ppl = math.exp(val_nll)
            if args.target_ppl and steps_to_target is None and val_ppl <= args.target_ppl:
                steps_to_target = total_steps
            print(f"[seed {seed}] epoch {ep:2d} | train ppl {math.exp(tr_nll):8.2f} | val ppl {val_ppl:8.2f} "
                  f"| {dt:6.1f}s | {ntok / dt:8.0f} tok/s | grad norm {gn:.2f}")
            if val_nll < best:
                best = val_nll
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else: # halve the learning rate when validation stops improving
                for g in opt.param_groups:
                    g["lr"] *= 0.5

        model.load_state_dict(best_sd)
        test_ppl = math.exp(evaluate(model, test))
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        print(f"[seed {seed}] TEST perplexity {test_ppl:.2f}")

        model.eval()
        prompt = test[0, :15].tolist()
        text = " ".join(itos[i] for i in model.generate(prompt, 60, temperature=0.8)).replace(" <eos>", "\n")
        print("sample:\n" + text + "\n")

        runs.append(dict(seed=seed, test_ppl=test_ppl, best_val_ppl=math.exp(best), params=n_params,
                         sec_per_epoch=float(np.mean(epoch_times)), tokens_per_sec=float(np.mean(tok_per_sec)),
                         peak_mem_mb=peak, steps_to_target=steps_to_target, mean_grad_norm=float(np.mean(gnorms))))

    ppls = [r["test_ppl"] for r in runs]
    summary = dict(args=vars(args), runs=runs, test_ppl_mean=float(np.mean(ppls)), test_ppl_std=float(np.std(ppls)))
    print(f"TEST perplexity over seeds: {summary['test_ppl_mean']:.2f} +/- {summary['test_ppl_std']:.2f}")
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
