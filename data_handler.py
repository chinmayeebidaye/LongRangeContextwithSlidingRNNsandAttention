# Updated on 12/5/2026 by Chinmayee 
# Used the same data_handler.py file from the original repo and added the following functions:
# 1. load_streams
# 2. batchify
# 3. _create_prompt_label_pairs

import torch
import nltk
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import hashlib
import random

from collections import Counter

kUNK = '<unk>'
kPAD = '<pad>'
kBOS = '<bos>'
PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
SPECIAL_TOKENS = [kPAD, kUNK, kBOS]


def raw_load_all_data(train_batch_size=32, test_batch_size=128, max_vocab=20000, vocab_min_freq=2, seed=0, split_proportions = [0.8, 0.1, 0.1], book=None):
    """
    Loads the entire Gutenberg Dataset as sentences, cleans the data, 
    and splits it into train, validation, and test sets.

    params: split_proportions = (train_percent, validation_percent, test_percent) -> MUST ADD TO 1

    Returns: (train_dataloader, validation_dataloader, test_dataloader)

    """
    data = _load_gutenberg_data(book)
    data = _clean_all_raw_Data(data)
    vocab, word2idx, idx2word = _get_vocab_dict(data, max_vocab, vocab_min_freq)
    data = _words_to_numbers(data, word2idx)
    data = _create_prompt_label_pairs(data)
    train, vali, test = _splitData(data, seed, proportions=split_proportions)

    rng = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=train_batch_size, collate_fn=collate_fn, shuffle=True, generator=rng)
    val_loader   = DataLoader(vali,  batch_size=test_batch_size,  collate_fn=collate_fn)
    test_loader  = DataLoader(test,  batch_size=test_batch_size,  collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, (vocab, word2idx, idx2word)


def _load_gutenberg_data(book=None):
    """
    Loads the subset of nltk.corpus.gutenberg data
    as sentences, specified by "book" - all books by default

    """
    # ['austen-emma.txt', 'austen-persuasion.txt', 'austen-sense.txt', 'bible-kjv.txt',
    # 'blake-poems.txt', 'bryant-stories.txt', 'burgess-busterbrown.txt',
    # 'carroll-alice.txt', 'chesterton-ball.txt', 'chesterton-brown.txt',
    # 'chesterton-thursday.txt', 'edgeworth-parents.txt', 'melville-moby_dick.txt',
    # 'milton-paradise.txt', 'shakespeare-caesar.txt', 'shakespeare-hamlet.txt',
    # 'shakespeare-macbeth.txt', 'whitman-leaves.txt']

    return nltk.corpus.gutenberg.sents(book)


def _clean_all_raw_Data(data):
    data = [[w.lower() for w in s] for s in data]
    data = [s + ["<eos>"] for s in data]

    """
        TODO: Implement cleaning
    """
    return data



def _get_vocab_dict(data, max_vocab, min_freq):
    """
    Builds Vocabulary with the top "max_vocab" words that have at least "min_freq" occurances

    Returns |V|, map[word2index], map[index2word]
    """

    counts = Counter([w for s in data for w in s])

    most_common_words = sorted([word for word, count in counts.most_common(max_vocab - 2) if count >= min_freq])

    word2ind = {kPAD: PAD_IDX, kUNK: UNK_IDX}
    ind2word = {PAD_IDX: kPAD, UNK_IDX: kUNK}

    for w in most_common_words:
        idx = len(word2ind)
        word2ind[w] = idx
        ind2word[idx] = w
    words = [kPAD, kUNK] + most_common_words

    return words, word2ind, ind2word

def _words_to_numbers(data, mapping: dict):
    """
    Converts words to index values based on the mapping dict provided
    Returns: [sentences] == [[words_index_values],[]....]

    """
    out = []
    kUNK_val = mapping.get(kUNK)
    for sentence in data:
        out.append([mapping.get(w, kUNK_val) for w in sentence])
    return out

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



def _create_prompt_label_pairs(sentences):
    """
        Creates a list of context, target pairs from each sentence.
        Return values in tuple are class torch.tensor
        
        Returns list(tuple(sentences[:-1], sentences[1:]))
    
    """
    return [(torch.tensor(s[:-1]), torch.tensor(s[1:])) for s in sentences]


def collate_fn(batch):
    inputs, targets = zip(*batch)
    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=PAD_IDX)
    targets_tensor = pad_sequence(targets, batch_first=True, padding_value=PAD_IDX)
    return inputs_padded, targets_tensor




def _splitData(data, seed, proportions = [0.8, 0.1, 0.1]):
    """
    Splits the data into 3 randomized sets based on the proportions

    params: split_proportions = (train_percent, validation_percent, test_percent) -> MUST ADD TO 1
    
    Returns: (train_data, validation_data, test_data)

    """

    rng = torch.Generator().manual_seed(seed+1)
    train_dataset, val_dataset, test_dataset = random_split(data, proportions, generator=rng)
    return train_dataset, val_dataset, test_dataset








def load_all_data_with_curated_tests(train_batch_size=64, test_batch_size=128):
    """
    WIP - NOT IMPLEMENTED YET

    Loads the entire Gutenberg Dataset as sentences, cleans the data, 
    and splits it into train, validation, and test sets.
    
    This test set is also divided into smaller sets of "Challenging" and "Easy" examples chosen by hand.

    params: split_proportions = (train_percent, validation_percent, test_percent) -> MUST ADD TO 1

    Returns: (train_dataloader, validation_dataloader, test_dataloader)

    """
    seed=0
    split_proportions = (0.8, 0.1, 0.1)

    data = _load_gutenberg_data()
    data = _clean_all_raw_Data(data)
    train, vali, test = _splitData(data, seed, proportions=split_proportions)

    easy, hard = _select_hard_and_easy_test_data(test)

    rng = torch.Generator().manual_seed(seed)
    train_loader     = DataLoader(train, batch_size=train_batch_size, shuffle=True, generator=rng)
    val_loader       = DataLoader(vali, batch_size=test_batch_size)
    test_loader      = DataLoader(test, batch_size=test_batch_size)
    easy_test_loader = DataLoader(easy, batch_size=test_batch_size)
    hard_test_loader = DataLoader(hard, batch_size=test_batch_size)


    return train_loader, val_loader, test_loader, easy_test_loader, hard_test_loader
    pass


def _select_hard_and_easy_test_data(test_data):
    """
    TODO: Determine some hard and easy data and select it
    
    Hard-coded splits data out to hard and easy sets.

    """
    raise NotImplementedError("Curated Test data not implemented yet")

    # List of indexes from the given test set which are hard or easy
    easy_idxs = []
    hard_idxs = []

    easy_test = [test_data[i] for i in easy_idxs]
    hard_test = [test_data[i] for i in hard_idxs]

    return easy_test, hard_test