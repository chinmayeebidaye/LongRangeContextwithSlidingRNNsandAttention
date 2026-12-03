# Sliding-Window RNN

Word-level language model for the COMP 5420 project *Long-range Context with a Sliding Window RNN*.

A plain RNN struggles to remember things far back. This model reads the text in short overlapping windows, keeps one summary per finished window, and uses attention over those summaries to help predict the next word.

## How it works

1. The text is cut into windows of `--n` words that overlap by `--overlap` words.
2. Each window runs an RNN from a zero hidden state. All windows share the same RNN weights and run in parallel.
3. The last hidden state of each window is its **summary**.
4. At every word, the current hidden state scores the summaries of earlier windows that have already finished. A softmax turns the scores into weights that add up to 1, and the weighted sum is the **context vector**.
5. The hidden state and the context vector together predict the next word.

Details:
- A window can only attend to windows that finished before the current word, so the model never sees the word it is predicting.
- Each window skips its first `overlap` positions when predicting, so every word is predicted exactly once.
- Summaries from earlier chunks are kept (without gradients) so attention can reach back past the current chunk.
- A learned "null" summary is always available, so the softmax is never empty at the start of the text.

## Setup

```
pip install torch numpy nltk
```

For GPU training, install the PyTorch build that matches your CUDA version from pytorch.org. The script uses the GPU automatically when one is available and prints `cuda` or `cpu` on its first line.

## Data

NLTK Gutenberg corpus. It downloads automatically on the first run, so internet is needed once. To download it ahead of time:

```
python -m nltk.downloader gutenberg punkt punkt_tab
```

Preprocessing:
- Lowercased, with an `<eos>` token added after each sentence.
- Each book is split contiguously 80% / 10% / 10% into train / validation / test, keeping sentence order.
- The vocabulary comes from the training split only, capped at `--max_vocab` words. Other words become `<unk>`.

## Run

```
python slidingwindow_rnn.py --selftest                      # checks the code (seconds)
python slidingwindow_rnn.py --epochs 1 --seeds 0            # quick test run
python slidingwindow_rnn.py --epochs 20                     # full run, 3 seeds
```

`--selftest` checks that the model cannot see future words, that every word is predicted once, and that the scratch RNN cell matches PyTorch's `nn.RNN`.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--n` | 32 | Window size in words |
| `--overlap` | 3 | Words shared by consecutive windows |
| `--win_per_chunk` | 4 | Windows processed per training step |
| `--mem_windows` | 32 | Old summaries kept for attention |
| `--impl` | scratch | `scratch` = our own RNN cell, `torch` = `nn.RNN` |
| `--emb` / `--hid` | 256 / 256 | Embedding and hidden size |
| `--dropout` | 0.3 | Dropout |
| `--batch` | 32 | Training batch size (number of parallel text streams) |
| `--eval_batch` | 10 | Validation and test batch size |
| `--epochs` | 10 | Training epochs |
| `--lr` | 0.001 | Learning rate (halved whenever validation does not improve) |
| `--clip` | 1.0 | Gradient clipping |
| `--max_vocab` | 20000 | Vocabulary size cap |
| `--target_ppl` | none | Record the steps needed to reach this validation perplexity |
| `--seeds` | 0 1 2 | Random seeds |
| `--out` | swrnn_results.json | Where results are saved |

## Ablations

Window size and overlap, with a separate output file per run:

```
python slidingwindow_rnn.py --n 16 --overlap 3 --out n16.json
python slidingwindow_rnn.py --n 64 --overlap 3 --out n64.json
python slidingwindow_rnn.py --n 32 --overlap 0 --out ov0.json
python slidingwindow_rnn.py --n 32 --overlap 16 --out ov50.json
```

## Output

The script prints training and validation perplexity per epoch, then test perplexity and a generated text sample for each seed. At the end it prints the mean ± std of test perplexity over seeds and writes the JSON file with, per seed:

- test and best validation perplexity
- parameter count
- seconds per epoch and tokens per second
- peak GPU memory (`null` on CPU)
- steps to the target perplexity (if `--target_ppl` is set)
- mean gradient norm

The JSON file is written only after all seeds finish, so a run stopped early saves nothing.

## Notes

- Compare speed only between runs that use the same `--impl`. The scratch cell loops in Python, and `nn.RNN` is much faster.
- Perplexity is only comparable between models trained on the same vocabulary and tokenization.
- Text generation recomputes the windows at every step. It is simple but gets slower for very long passages.
