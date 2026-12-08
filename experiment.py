"""
One runner for all three models on IDENTICAL data.

    python experiment.py                                   # RNN + LSTM + sliding-window RNN, same data
    python experiment.py --models swrnn --n 64 --overlap 8 # one model, own settings
    python experiment.py --sweep n=16,32,64 --sweep overlap=0,3 --models swrnn
    python experiment.py --config my_params.json           # any flag can live in a JSON file

Everything below is a flag, so every parameter can be tuned per algorithm
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import shared_data as sd
from pytorch_RNN import RNNModel
from pytorch_LSTM import LSTMModel
from slidingwindow_rnn import SlidingWindowRNN

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# which flags only matter for which model (anything not listed here applies to every model)
SW_ONLY = {"n", "overlap", "win_per_chunk", "mem_windows", "impl"}
BASE_ONLY = {"layers", "bptt"}
MODEL_ONLY = {"rnn": BASE_ONLY, "lstm": BASE_ONLY, "swrnn": SW_ONLY}
ALL_SPECIFIC = SW_ONLY | BASE_ONLY


# models (one file each)
# rnn   -> pytorch_RNN.py          RNNModel          (nn.RNN)
# lstm  -> pytorch_LSTM.py         LSTMModel         (nn.LSTM)
# swrnn -> slidingwindow_rnn.py    SlidingWindowRNN  (windows + attention over summaries)
def build_model(name, V, a):
    if name == "swrnn":
        return SlidingWindowRNN(V, a.impl, a.emb, a.hid, a.n, a.overlap, a.win_per_chunk, a.mem_windows, a.dropout)
    bptt = a.bptt if a.bptt > 0 else a.win_per_chunk * (a.n - a.overlap)  # match the window model's step size
    cls = RNNModel if name == "rnn" else LSTMModel
    return cls(V, a.emb, a.hid, a.layers, a.dropout, bptt)


# data prep (shared)
def prepare_data(streams, a, device):
    """Batchify and trim. Trimming uses the sliding-window chunk geometry so every model
    is trained / scored on exactly the same tensors."""
    s = (a.win_per_chunk - 1) * (a.n - a.overlap) + a.n + 1 # tokens read per chunk
    adv = a.win_per_chunk * (a.n - a.overlap) # step between chunks

    def trim(x):
        assert x.size(1) >= s
        return x[:, : s + ((x.size(1) - s) // adv) * adv].contiguous().to(device)

    frac = a.debug_fraction
    cut = lambda t: t[: max(int(len(t) * frac), 1)]
    return (trim(sd.batchify(cut(streams["train"]), a.batch)),
            trim(sd.batchify(cut(streams["val"]), a.eval_batch)),
            trim(sd.batchify(cut(streams["test"]), a.eval_batch)))


# train / eval
def _steps(model, data):
    """Yield (logits, targets, positions, valid_mask) for every step of either data layout.
    Stream (a tensor): hidden state / memory is carried between chunks.
    Sentences (a list of padded batches): fresh state per batch, padding ignored via valid_mask."""
    if torch.is_tensor(data):
        state = model.init_state(data.size(0), data.device)
        for c, chunk in model.iter_chunks(data):
            logits, tgt, state = model.step(chunk, state, c == 0)
            yield logits, tgt, torch.arange(tgt.size(1), device=tgt.device), None
    else:
        dev = next(model.parameters()).device
        for batch in data:
            logits, tgt, pos = model.sent_step(batch.to(dev))
            yield logits, tgt, pos, tgt != sd.PAD_IDX


def count_steps(model, data):
    return len(data) if isinstance(data, list) else sum(1 for _ in model.iter_chunks(data))


def run_epoch(model, data, opt=None, clip=1.0, topk=False, mid_steps=(), mid_cb=None):
    """One pass over `data`. Trains if opt is given, otherwise evaluates (no grad).
    topk=True also records top-1/top-5 accuracy and accuracy by position
    (position in the sentence in sentence mode, position inside the chunk in stream mode)."""
    train = opt is not None
    model.train(train)
    tot = n_tok = top1 = top5 = 0
    norms = []
    pos_c, pos_n = np.zeros(0), np.zeros(0)
    with torch.set_grad_enabled(train):
        for i, (logits, tgt, pos, valid) in enumerate(_steps(model, data)):
            flat_logits, flat_tgt = logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)
            if valid is None:
                loss_sum, n = F.cross_entropy(flat_logits, flat_tgt, reduction="sum"), tgt.numel()
            else:
                loss_sum = F.cross_entropy(flat_logits, flat_tgt, ignore_index=sd.PAD_IDX, reduction="sum")
                n = int(valid.sum())
            if train:
                opt.zero_grad(set_to_none=True)
                (loss_sum / n).backward()
                norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip)))
                opt.step()
            if topk:
                t5 = logits.topk(5, dim=-1).indices
                hit1 = t5[..., 0] == tgt
                hit5 = (t5 == tgt.unsqueeze(-1)).any(-1)
                if valid is not None:
                    hit1, hit5 = hit1 & valid, hit5 & valid
                top1 += hit1.sum().item()
                top5 += hit5.sum().item()
                p = pos.cpu().numpy()
                if p.max() >= len(pos_c):
                    grow = p.max() + 1 - len(pos_c)
                    pos_c, pos_n = np.pad(pos_c, (0, grow)), np.pad(pos_n, (0, grow))
                np.add.at(pos_c, p, hit1.sum(0).cpu().numpy())
                np.add.at(pos_n, p, (valid.sum(0) if valid is not None else torch.full_like(pos, tgt.size(0))).cpu().numpy())
            tot += loss_sum.item()
            n_tok += n
            if train and mid_cb is not None and i in mid_steps:
                mid_cb(i)          # extra validation point inside the epoch (logging only)
                model.train(True)
    return dict(nll=tot / n_tok, tokens=n_tok, top1=top1 / n_tok, top5=top5 / n_tok,
                grad_norm=float(np.mean(norms)) if norms else None, steps=len(norms),
                acc_by_pos=(pos_c / np.maximum(pos_n, 1))[: int(np.flatnonzero(pos_n)[-1]) + 1].round(4).tolist() if topk else None)


def make_optimizer(model, a):
    cls = dict(adam=torch.optim.Adam, adamw=torch.optim.AdamW, adamax=torch.optim.Adamax, sgd=torch.optim.SGD)[a.optimizer]
    return cls(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)


def make_scheduler(opt, a):
    S = torch.optim.lr_scheduler
    if a.scheduler == "plateau": # lower LR when validation stops improving
        return S.ReduceLROnPlateau(opt, mode="min", factor=a.sched_factor, patience=a.sched_patience, min_lr=a.min_lr)
    if a.scheduler == "step":
        return S.StepLR(opt, step_size=a.sched_step, gamma=a.sched_gamma)
    if a.scheduler == "cosine":
        return S.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.min_lr)
    return None


def make_prompts(a, test):
    """Same prompts for every model."""
    if a.data_mode == "sentence": # first few tokens (starting with <bos>) of evenly spaced test sentences
        cands = [t.tolist() for t in test if len(t) >= a.sent_prompt_len + 3]
        offs = np.linspace(0, len(cands) - 1, a.gen_prompts, dtype=int)
        return [cands[o][:a.sent_prompt_len] for o in offs]
    stream = test[0].tolist()
    offs = np.linspace(0, len(stream) - a.prompt_len - 1, a.gen_prompts, dtype=int)
    return [stream[o:o + a.prompt_len] for o in offs]


def generation_report(model, prompts, itos, a, seed):
    """Returns samples + simple diversity numbers."""
    model.eval()
    stop = itos.index(sd.kEOS) if a.data_mode == "sentence" else None
    samples, gen_all = [], []
    torch.manual_seed(seed)
    txt = lambda xs: " ".join(itos[i] for i in xs if itos[i] not in ("<bos>", "<pad>")).replace(" <eos>", " .\n").replace("<eos>", ".")
    for prompt in prompts:
        ids = model.generate(prompt, a.gen_tokens, a.temperature, a.greedy, a.top_k, stop)
        gen_all.append(ids[len(prompt):])
        samples.append(dict(prompt=txt(prompt), generated=txt(ids[len(prompt):])))

    def distinct(n):
        grams = [tuple(g[i:i + n]) for g in gen_all for i in range(len(g) - n + 1)]
        return len(set(grams)) / max(len(grams), 1)
    return samples, dict(distinct1=distinct(1), distinct2=distinct(2), repeat3=1 - distinct(3),
                         mean_len=float(np.mean([len(g) for g in gen_all])),
                         ended_rate=float(np.mean([bool(g) and g[-1] == stop for g in gen_all])) if stop is not None else None)


def run_one(name, a, streams, device, seed, label):
    run_start = time.time()
    set_seed(seed)
    sent = a.data_mode == "sentence"
    if sent:
        frac = a.debug_fraction
        cut = lambda xs: xs[: max(int(len(xs) * frac), 1)]
        train_s, test_s = cut(streams["train"]), cut(streams["test"])
        val = sd.sentence_batches(cut(streams["val"]), a.sent_eval_batch)
        test = sd.sentence_batches(test_s, a.sent_eval_batch)
        train = None
    else:
        train, val, test = prepare_data(streams, a, device)
    V = len(streams["itos"])
    model = build_model(name, V, a).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_optimizer(model, a)
    sched = make_scheduler(opt, a)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best, best_sd, best_ep, bad, hist, total_steps, steps_to_target = math.inf, None, 0, 0, [], 0, None
    stopped_early = False
    for ep in range(1, a.epochs + 1):
        ep_start = time.time()
        mids, mid_time = [], [0.0]
        if sent: # new shuffle every epoch, identical order for every model with the same seed
            train = sd.sentence_batches(train_s, a.batch, shuffle=True, seed=seed * 1000 + ep)
        n_steps = count_steps(model, train)
        mid_steps = set(np.linspace(0, n_steps - 1, a.evals_per_epoch + 1, dtype=int)[1:-1].tolist())
        prep_sec = time.time() - ep_start  # building / shuffling batches: not training time

        def mid_eval(i): # extra validation point: timed so it can be subtracted
            m0 = time.time()
            mids.append(math.exp(run_epoch(model, val)["nll"]))
            torch.cuda.synchronize() if device == "cuda" else None
            mid_time[0] += time.time() - m0

        t0 = time.time()
        tr = run_epoch(model, train, opt, a.clip, topk=a.train_acc, mid_steps=mid_steps, mid_cb=mid_eval)
        torch.cuda.synchronize() if device == "cuda" else None
        dt = time.time() - t0 - mid_time[0]  # pure training time (no data prep, no extra evals)
        total_steps += tr["steps"]
        v0 = time.time()
        va = run_epoch(model, val, topk=True)
        torch.cuda.synchronize() if device == "cuda" else None
        val_sec = time.time() - v0
        wall_sec = time.time() - ep_start
        lr_now = opt.param_groups[0]["lr"]
        val_ppl = math.exp(va["nll"])
        if a.target_ppl and steps_to_target is None and val_ppl <= a.target_ppl:
            steps_to_target = total_steps
        hist.append(dict(epoch=ep, train_ppl=math.exp(tr["nll"]), val_ppl=val_ppl,
                         train_top1=tr["top1"] if a.train_acc else None, train_top5=tr["top5"] if a.train_acc else None,
                         val_top1=va["top1"], val_top5=va["top5"], sec=dt, tok_per_sec=tr["tokens"] / dt,
                         val_sec=val_sec, mid_eval_sec=mid_time[0], data_prep_sec=prep_sec, epoch_wall_sec=wall_sec,
                         cum_train_sec=sum(h["sec"] for h in hist) + dt,
                         cum_wall_sec=sum(h["epoch_wall_sec"] for h in hist) + wall_sec,
                         grad_norm=tr["grad_norm"], lr=lr_now, mid_val_ppl=mids,
                         train_acc_by_pos=tr["acc_by_pos"], val_acc_by_pos=va["acc_by_pos"]))
        print(f"[{name} seed {seed}] ep {ep:2d} | train ppl {hist[-1]['train_ppl']:8.2f} | val ppl {val_ppl:8.2f} "
              f"| val acc {va['top1']:.3f} (top5 {va['top5']:.3f}) | lr {lr_now:.1e} | train {dt:5.1f}s + val {val_sec:4.1f}s")

        if va["nll"] < best - a.min_delta:
            best, best_ep, bad = va["nll"], ep, 0
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if sched is not None:
            sched.step(va["nll"]) if a.scheduler == "plateau" else sched.step()
        if a.patience > 0 and bad >= a.patience:
            print(f"[{name} seed {seed}] early stop: no val improvement for {bad} epochs; best epoch {best_ep}")
            stopped_early = True
            break

    model.load_state_dict(best_sd)
    t1 = time.time()
    te = run_epoch(model, test, topk=True)
    torch.cuda.synchronize() if device == "cuda" else None
    test_sec = time.time() - t1
    if a.save_best:
        torch.save(model.state_dict(), os.path.join(a.out_dir, f"{a.tag}_{name}_seed{seed}.pt"))
    prompts = make_prompts(a, test_s if sent else test)
    g0 = time.time()
    samples, gen = generation_report(model, prompts, streams["itos"], a, seed)
    gen_sec = time.time() - g0
    # per-run files: epoch history (CSV) and generated samples (text)
    scalar = [k for k in hist[0] if not isinstance(hist[0][k], list)]
    with open(os.path.join(a.out_dir, f"{label}_history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scalar + ["mid_val_ppl"], extrasaction="ignore")
        w.writeheader()
        for h in hist:
            w.writerow({**h, "mid_val_ppl": " ".join(f"{x:.2f}" for x in h["mid_val_ppl"])})
    with open(os.path.join(a.out_dir, f"{label}_samples.txt"), "w") as f:
        for i, smp in enumerate(samples):
            f.write(f"--- prompt {i} ---\n{smp['prompt']}\n--- generated ---\n{smp['generated']}\n\n")
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    best_h = hist[best_ep - 1]
    train_total = float(sum(h["sec"] for h in hist))
    wall_total = time.time() - run_start
    print(f"[{name} seed {seed}] TIME training {train_total:.0f}s over {len(hist)} epochs "
          f"(best epoch {best_ep} reached after {best_h['cum_train_sec']:.0f}s of training) | whole run {wall_total:.0f}s")
    print(f"[{name} seed {seed}] TEST ppl {math.exp(te['nll']):.2f} | acc {te['top1']:.3f} | top5 {te['top5']:.3f} "
          f"| scored {te['tokens']:,} tokens")
    return dict(model=name, seed=seed, test_ppl=math.exp(te["nll"]), test_top1=te["top1"], test_top5=te["top5"],
                best_val_ppl=math.exp(best), best_epoch=best_ep, epochs_run=len(hist), stopped_early=stopped_early,
                final_lr=hist[-1]["lr"], params=n_params, scored_test_tokens=te["tokens"],
                sec_per_epoch=float(np.mean([h["sec"] for h in hist])),
                tokens_per_sec=float(np.mean([h["tok_per_sec"] for h in hist])),
                peak_mem_mb=peak, mean_grad_norm=float(np.mean([h["grad_norm"] for h in hist])),
                steps_to_target=steps_to_target, generation=gen, samples=samples, history=hist,
                test_acc_by_pos=te["acc_by_pos"], test_nll=te["nll"], train_seconds=train_total,
                train_sec_to_best=best_h["cum_train_sec"], wall_sec_to_best=best_h["cum_wall_sec"],
                sec_first_epoch=hist[0]["sec"], val_seconds=float(sum(h["val_sec"] for h in hist)),
                data_prep_seconds=float(sum(h["data_prep_sec"] for h in hist)),
                test_eval_sec=test_sec, gen_sec=gen_sec, wall_seconds=wall_total,
                label=label)


# CLI
def build_parser():
    p = argparse.ArgumentParser(description="Train/compare RNN, LSTM and sliding-window RNN on identical data")
    g = p.add_argument_group("what to run")
    g.add_argument("--models", nargs="+", choices=["rnn", "lstm", "swrnn"], default=["rnn", "lstm", "swrnn"])
    g.add_argument("--seeds", type=int, nargs="+", default=[0])
    g.add_argument("--config", help="JSON file; keys are flag names (command line still wins)")
    g.add_argument("--sweep", action="append", default=[], metavar="NAME=v1,v2,..",
                   help="try several values of one flag; repeat for a grid")
    g = p.add_argument_group("data (shared by every model)")
    g.add_argument("--data_mode", choices=["stream", "sentence"], default="stream",
                   help="stream = one continuous text per split; sentence = every sentence on its own")
    g.add_argument("--max_sent_len", type=int, default=128, help="sentence mode: drop longer sentences (about 1%%)")
    g.add_argument("--sent_eval_batch", type=int, default=64, help="sentence mode: sentences per eval batch")
    g.add_argument("--sent_prompt_len", type=int, default=5, help="sentence mode: prompt tokens incl. <bos>")
    g.add_argument("--max_vocab", type=int, default=20000)
    g.add_argument("--split_unit", choices=["sentence", "paragraph"], default="sentence",
                   help="where the 80/10/10 cut may fall")
    g.add_argument("--para_tokens", action="store_true", help="add a <para> token at paragraph ends")
    g.add_argument("--debug_fraction", type=float, default=1.0, help="use only this fraction of each split (smoke tests)")
    g = p.add_argument_group("model (all)")
    g.add_argument("--emb", type=int, default=256)
    g.add_argument("--hid", type=int, default=256)
    g.add_argument("--dropout", type=float, default=0.3)
    g = p.add_argument_group("RNN / LSTM only")
    g.add_argument("--layers", type=int, default=1)
    g.add_argument("--bptt", type=int, default=0, help="tokens per step; 0 = same as the window model's step")
    g = p.add_argument_group("sliding-window RNN only")
    g.add_argument("--impl", choices=["scratch", "torch"], default="scratch")
    g.add_argument("--n", type=int, default=32, help="window size (tokens)")
    g.add_argument("--overlap", type=int, default=3)
    g.add_argument("--win_per_chunk", type=int, default=4)
    g.add_argument("--mem_windows", type=int, default=32)
    g = p.add_argument_group("training")
    g.add_argument("--batch", type=int, default=32)
    g.add_argument("--eval_batch", type=int, default=10)
    g.add_argument("--epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--optimizer", choices=["adam", "adamw", "adamax", "sgd"], default="adam")
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--clip", type=float, default=1.0)
    g = p.add_argument_group("learning-rate scheduler + early stopping (anti-overtraining)")
    g.add_argument("--scheduler", choices=["plateau", "step", "cosine", "none"], default="plateau")
    g.add_argument("--sched_factor", type=float, default=0.5, help="plateau: LR multiplier on a bad epoch")
    g.add_argument("--sched_patience", type=int, default=1, help="plateau: bad epochs before LR drop")
    g.add_argument("--sched_step", type=int, default=3, help="step: epochs between drops")
    g.add_argument("--sched_gamma", type=float, default=0.5, help="step: LR multiplier")
    g.add_argument("--min_lr", type=float, default=1e-5)
    g.add_argument("--patience", type=int, default=4, help="stop after this many epochs without val gain (0 = never)")
    g.add_argument("--min_delta", type=float, default=1e-3, help="smallest val-loss drop that counts as progress")
    g.add_argument("--evals_per_epoch", type=int, default=1,
                   help="validation points per epoch; extras are logged only (LR/early stopping use the epoch end)")
    g.add_argument("--train_acc", action=argparse.BooleanOptionalAction, default=True,
                   help="also compute train top-1/top-5 accuracy each epoch")
    g.add_argument("--target_ppl", type=float, default=None, help="record steps needed to reach this val ppl")
    g = p.add_argument_group("generation")
    g.add_argument("--gen_tokens", type=int, default=60)
    g.add_argument("--gen_prompts", type=int, default=3)
    g.add_argument("--prompt_len", type=int, default=15)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top_k", type=int, default=0, help="0 = sample from the full distribution")
    g.add_argument("--greedy", action="store_true")
    g = p.add_argument_group("output")
    g.add_argument("--out_dir", default="results")
    g.add_argument("--tag", default="run")
    g.add_argument("--save_best", action="store_true", help="also save best weights (.pt) per run")
    return p


def parse_args():
    p = build_parser()
    pre, _ = p.parse_known_args()
    if pre.config:
        cfg = json.load(open(pre.config))
        bad = [k for k in cfg if not hasattr(pre, k)]
        if bad:
            raise SystemExit(f"unknown keys in config: {bad}")
        p.set_defaults(**cfg)
    return p.parse_args()


def cast_like(old, text):
    if isinstance(old, bool):
        return text.lower() in ("1", "true", "yes")
    if old is None:
        return float(text)
    return type(old)(text)


def expand_sweeps(a):
    names, grids = [], []
    for item in a.sweep:
        name, vals = item.split("=", 1)
        if not hasattr(a, name):
            raise SystemExit(f"--sweep: unknown flag '{name}'")
        names.append(name)
        grids.append([cast_like(getattr(a, name), v) for v in vals.split(",")])
    return [dict(zip(names, combo)) for combo in itertools.product(*grids)] if names else [{}]


def summarize(rows):
    """rows: list of (model, params dict, [run dicts over seeds])"""
    out = []
    for model, params, runs in rows:
        f = lambda k: [r[k] for r in runs]
        out.append(dict(model=model, **params, seeds=len(runs),
                        test_ppl=np.mean(f("test_ppl")), test_ppl_std=np.std(f("test_ppl")),
                        test_top1=np.mean(f("test_top1")), test_top5=np.mean(f("test_top5")),
                        best_val_ppl=np.mean(f("best_val_ppl")), epochs_run=np.mean(f("epochs_run")),
                        sec_per_epoch=np.mean(f("sec_per_epoch")), tokens_per_sec=np.mean(f("tokens_per_sec")),
                        train_seconds=np.mean(f("train_seconds")), train_sec_to_best=np.mean(f("train_sec_to_best")),
                        wall_seconds=np.mean(f("wall_seconds")),
                        params_count=runs[0]["params"], distinct2=np.mean([r["generation"]["distinct2"] for r in runs]),
                        repeat3=np.mean([r["generation"]["repeat3"] for r in runs]),
                        scored_test_tokens=runs[0]["scored_test_tokens"]))
    return out


def write_outputs(a, rows, all_runs, sweep_names, final=False):
    summary = summarize(rows)
    cols = ["model"] + sweep_names + ["test_ppl", "test_ppl_std", "test_top1", "test_top5", "best_val_ppl",
                                      "epochs_run", "sec_per_epoch", "tokens_per_sec", "train_seconds",
                                      "train_sec_to_best", "wall_seconds", "params_count",
                                      "distinct2", "repeat3", "scored_test_tokens"]
    base = os.path.join(a.out_dir, a.tag)
    with open(base + "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)
    with open(base + "_runs.json", "w") as f:
        json.dump(dict(args=vars(a), torch=torch.__version__, summary=summary, runs=all_runs), f, indent=2, default=float)
    if final:
        counts = {r["scored_test_tokens"] for r in summary}
        if len(counts) > 1 and not sweep_names:
            print(f"\nNOTE: models scored different token counts {sorted(counts)} (check --bptt / window settings)")
        print("\n" + " | ".join(f"{c:>12}" for c in cols))
        for r in summary:
            print(" | ".join(f"{(f'{r[c]:.3f}' if isinstance(r.get(c), float) else str(r.get(c, '-'))):>12}" for c in cols))
        print(f"\nsaved {base}_summary.csv and {base}_runs.json (+ per-run *_history.csv and *_samples.txt)")


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    combos = expand_sweeps(a)
    sweep_names = sorted({k for c in combos for k in c})

    data_cache, rows, all_runs = {}, [], []
    seen = set()
    for combo in combos:
        for model_name in a.models:   # models run one after another on the same data
            # only vary the flags this model actually uses; skip duplicate settings
            use = {k: v for k, v in combo.items() if k not in ALL_SPECIFIC or k in MODEL_ONLY[model_name]}
            key = (model_name, tuple(sorted(use.items())))
            if key in seen:
                continue
            seen.add(key)
            ca = argparse.Namespace(**{**vars(a), **combo})
            dk = (ca.data_mode, ca.max_vocab, ca.split_unit, ca.para_tokens, ca.max_sent_len)
            if dk not in data_cache:
                data_cache[dk] = (sd.load_sentences(ca.max_vocab, ca.max_sent_len) if ca.data_mode == "sentence"
                                  else sd.load_streams(ca.max_vocab, ca.split_unit, ca.para_tokens))
                st = dict(data_cache[dk]["stats"], fingerprint=sd.fingerprint(data_cache[dk]), device=device)
                print(f"DATA {dk}: vocab {st['vocab']} | train {st['train_tokens']:,} val {st['val_tokens']:,} "
                      f"test {st['test_tokens']:,} tokens | <unk> in test {st['unk_rate_test']:.1%} "
                      f"| fingerprint {st['fingerprint']} | {device}")
                with open(os.path.join(a.out_dir, f"{a.tag}_data_{st['fingerprint']}.json"), "w") as f:
                    json.dump(dict(st, first_vocab=data_cache[dk]["itos"][:50]), f, indent=2)
            tag_params = "_".join(f"{k}{v}" for k, v in sorted(use.items()))
            print(f"\n=== {model_name} {use} ===")
            runs = []
            for s in a.seeds:
                label = f"{a.tag}_{model_name}" + (f"_{tag_params}" if tag_params else "") + f"_seed{s}"
                runs.append(run_one(model_name, ca, data_cache[dk], device, s, label))
                # save after every finished run so a crash never loses earlier results
                write_outputs(a, rows + [(model_name, use, runs)], all_runs + [dict(r, params_used=use) for r in runs], sweep_names)
            rows.append((model_name, use, runs))
            all_runs += [dict(r, params_used=use) for r in runs]

    write_outputs(a, rows, all_runs, sweep_names, final=True)


if __name__ == "__main__":
    main()
