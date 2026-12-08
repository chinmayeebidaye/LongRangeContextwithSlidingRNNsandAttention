"""
Shared data for ALL models (RNN, LSTM, Sliding-Window RNN) - update made by Chinmayee 

Same structure as the old data_handler.py (small private helpers, PAD_IDX / UNK_IDX, vocab maps),
with the fixes that make the comparison fair:
  * Each book is split CONTIGUOUSLY 80/10/10 in reading order (no shuffling), so long-range
    context is real and the test set is genuinely unseen.
  * The vocabulary is built from the TRAIN split only (no test words leak into training).
    Everything else becomes <unk>.
  * One call returns one set of train / val / test data plus one vocabulary, used by every model.

Special ids are the same in both modes:  0 = <pad>,  1 = <unk>,  2 = <bos>  (real words start at 3).
Two layouts:
  * load_streams() -> one long token stream per split (context runs across sentences)
  * load_sentences() -> every sentence is its own example  [<bos> w1 ... wk <eos>]
"""
import hashlib
import random
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence

kPAD, kUNK, kBOS = "<pad>", "<unk>", "<bos>"
kEOS, kPARA = "<eos>", "<para>"
PAD_IDX, UNK_IDX, BOS_IDX = 0, 1, 2
SPECIALS = [kPAD, kUNK, kBOS]

def _load_gutenberg_books(book=None):
    """Yield (book_id, paragraphs) where paragraphs = list of paragraphs = list of sentences = list of words.
    book = a single NLTK file id (e.g. 'austen-emma.txt') or None for all 18 books."""
    import nltk
    for pkg in ("gutenberg", "punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)
    from nltk.corpus import gutenberg

    ids = [book] if book else gutenberg.fileids()
    for fid in ids:
        yield fid, gutenberg.paras(fid)


def _clean_sentence(words):
    """Cleaning step: lowercase and add <eos>. (Put any extra cleaning here.)"""
    return [w.lower() for w in words] + [kEOS]


def _books_as_units(split_unit="sentence", para_tokens=False, book=None):
    """Yield (book_id, [unit, ...]) where each unit is a list of tokens.
    split_unit="sentence": the 80/10/10 cut may fall between any two sentences.
    split_unit="paragraph": the cut only falls between paragraphs.
    para_tokens=True adds a <para> token after the last sentence of every paragraph."""
    for fid, paras in _load_gutenberg_books(book):
        units = []
        for para in paras:
            sents = [_clean_sentence(s) for s in para]
            if para_tokens and sents:
                sents[-1].append(kPARA)
            if split_unit == "paragraph":
                units.append([t for s in sents for t in s])
            else:
                units += sents
        yield fid, units


def _split_points(n, proportions):
    return int(proportions[0] * n), int((proportions[0] + proportions[1]) * n)


def _get_vocab_dict(train_tokens, max_vocab):
    """Vocabulary from TRAIN tokens only: [<pad>, <unk>, <bos>] + the most frequent words.
    Returns (words, word2idx, idx2word)."""
    counts = Counter(train_tokens)
    keep = [w for w, _ in counts.most_common(max_vocab - len(SPECIALS)) if w not in SPECIALS]
    words = SPECIALS + keep
    word2idx = {w: i for i, w in enumerate(words)}
    idx2word = {i: w for i, w in enumerate(words)}
    return words, word2idx, idx2word


def _words_to_numbers(tokens, word2idx):
    return [word2idx.get(w, UNK_IDX) for w in tokens]


def load_streams(max_vocab=20000, split_unit="sentence", para_tokens=False,
                 proportions=(0.8, 0.1, 0.1), book=None):
    """Return dict with 1-D id tensors train/val/test, itos list, word2idx and stats."""
    assert abs(sum(proportions) - 1.0) < 1e-9
    train, val, test = [], [], []
    for _, units in _books_as_units(split_unit, para_tokens, book):
        a, b = _split_points(len(units), proportions)
        train += [t for u in units[:a] for t in u]
        val += [t for u in units[a:b] for t in u]
        test += [t for u in units[b:] for t in u]

    itos, stoi, _ = _get_vocab_dict(train, max_vocab)
    enc = lambda toks: torch.tensor(_words_to_numbers(toks, stoi), dtype=torch.long)
    out = dict(train=enc(train), val=enc(val), test=enc(test), itos=itos, word2idx=stoi)
    out["stats"] = dict(
        vocab=len(itos), train_tokens=len(train), val_tokens=len(val), test_tokens=len(test),
        unk_rate_test=float((out["test"] == UNK_IDX).float().mean()),
        split_unit=split_unit, para_tokens=para_tokens,
    )
    return out


def batchify(ids, batch_size):
    """One long stream -> batch_size parallel contiguous streams, shape (B, L)."""
    n = ids.numel() // batch_size
    return ids[: n * batch_size].view(batch_size, n)


def load_sentences(max_vocab=20000, max_sent_len=128, proportions=(0.8, 0.1, 0.1), book=None):
    """Every sentence is its own example: [<bos>, w1, ..., wk, <eos>]  (input = s[:-1], target = s[1:]),
    so every word is predicted once and context resets at each sentence.
    Same contiguous per-book split and train-only vocabulary as load_streams.
    Sentences longer than max_sent_len (about 0.8%) are dropped from every split."""
    assert abs(sum(proportions) - 1.0) < 1e-9
    train, val, test, excluded = [], [], [], 0
    for _, units in _books_as_units("sentence", False, book):
        a, b = _split_points(len(units), proportions)
        for dest, part in ((train, units[:a]), (val, units[a:b]), (test, units[b:])):
            for u in part:
                if len(u) + 1 > max_sent_len: # +1 for <bos>
                    excluded += 1
                else:
                    dest.append(u)

    itos, stoi, _ = _get_vocab_dict([w for u in train for w in u], max_vocab)
    enc = lambda u: torch.tensor([BOS_IDX] + _words_to_numbers(u, stoi), dtype=torch.long)
    out = dict(train=[enc(u) for u in train], val=[enc(u) for u in val], test=[enc(u) for u in test],
               itos=itos, word2idx=stoi)
    scored = lambda xs: sum(len(t) - 1 for t in xs) # target tokens
    test_targets = torch.cat([t[1:] for t in out["test"]])
    out["stats"] = dict(
        vocab=len(itos), train_tokens=scored(out["train"]), val_tokens=scored(out["val"]),
        test_tokens=scored(out["test"]), unk_rate_test=float((test_targets == UNK_IDX).float().mean()),
        train_sentences=len(out["train"]), val_sentences=len(out["val"]), test_sentences=len(out["test"]),
        excluded_long_sentences=excluded, max_sent_len=max_sent_len, split_unit="sentence", para_tokens=False,
    )
    return out


def sentence_batches(sents, batch_size, shuffle=False, seed=0, bucket=50):
    """List of padded (B, T) batches (padding = PAD_IDX at the end). Sentences are grouped by length
    inside blocks of batch_size*bucket (less padding); batches are shuffled if shuffle=True."""
    rng = random.Random(seed)
    idx = list(range(len(sents)))
    if shuffle:
        rng.shuffle(idx)
    batches, block = [], batch_size * bucket
    for i in range(0, len(idx), block):
        part = sorted(idx[i:i + block], key=lambda j: len(sents[j]))
        batches += [part[k:k + batch_size] for k in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return [pad_sequence([sents[j] for j in b], batch_first=True, padding_value=PAD_IDX) for b in batches]


def fingerprint(data):
    """Short hash of the three splits + vocab. Same hash = same data."""
    h = hashlib.md5()
    for k in ("train", "val", "test"):
        x = data[k]
        h.update((torch.cat(x) if isinstance(x, list) else x).numpy().tobytes())
    h.update(" ".join(data["itos"]).encode())
    return h.hexdigest()[:10]
