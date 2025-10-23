#Author: James Shatalov-Stein
"""Preps data for a seq2seq generator of lines of Russian poetry"""
import os
from typing import Tuple, Sequence, Set, Iterator
import random
from torch import long, zeros, tensor, Tensor

def load_poem(filestream, vocab=set(), tokenizer=None):
    """A generator that loads a poem file as tuples of sequential lines."""
    prev_line = None
    for line in filestream:
        new_line = line.strip()
        if new_line:
            if prev_line:
                yield prev_line, new_line
                vocab.update({x for x in tokenizer(new_line.lower())})
            prev_line = new_line

def load_poems(dir, train_val_ratio=0.9, tokenizer=None) -> Tuple[Sequence[Tuple[str, str]], Sequence[Tuple[str, str]], Set[str]]:
    """dir: str, A flat directory of .txt files
    train_val_ratio: float, a training set size:validation set size ratio
    tokenizer: a callable that takes a string and returns a sequence of tokens.

    This function loads in poems and outputs a train file and a validation file
    as well as a vocabulary set of word seen by the model."""
    # TODO: Think and then remove flat directory requirement if that is smart
    files = os.listdir(dir)
    random.shuffle(files)
    divider = int(len(files)*train_val_ratio)
    train = files[:divider]
    val = files[divider:]
    train_lines = []
    vocab = set()
    for file in train:
        with open(dir + os.path.sep + file, 'rt') as f:
           train_lines.extend(load_poem(f))
    val_lines = []
    for file in val:
        with open(dir + os.path.sep + file, 'rt') as f:
            val_lines.extend(load_poem(f))

    return train_lines, val_lines, vocab

def dump_poems(file_path, lines) -> None:
    """Writes the tuples of sequential lines as a TSV """
    random.shuffle(lines)
    with open(file_path, 'wt') as f:
        for line in lines:
            print(f'{line[0]}\t{line[1]}', file=f)


# TODO:
# Think about if pad and batch belong in data prep file.
def pad(batch, tokenizer, stoi) -> Tuple[Tensor, Tensor, int, int]:
    """batch: Pads lines in a batch to make them all the same length.
    tokenizer: a callable that returns a sequence of tokens when a line of poetry is input.
    stoi: dict, String to Integer dictionary that maps known words in the vocabulary to an index.
    """
    highest_x = max(len(tokenizer(x)) for x, y in batch)
    highest_y = max(len(tokenizer(y)) for x, y in batch)

    X = zeros((len(batch), highest_x), dtype=long)
    Y = zeros((len(batch), highest_y), dtype=long)
    for index in range(len(batch)):
        x = tokenizer(batch[index][0])
        x = [stoi.get(_, stoi["[UNK]"]) for _ in x]
        y = tokenizer(batch[index][1])
        y = [stoi.get(_, stoi["[UNK]"]) for _ in y]
        X[index, :len(x)] += tensor(x, dtype=long)
        Y[index, :len(y)] += tensor(y, dtype=long)
    return X, Y, highest_x, highest_y

def batchify(data_file, batch_size=32, tokenizer=None, stoi=None) -> Iterator[Tensor]:
    """Takes a TSV data file and loads it into batches."""
    with open(data_file, 'rt') as f:
        done = False
        while not done:
            batch = []
            for _ in range(batch_size):
                line = f.readline().strip().lower()
                if line:
                    batch.append(line.split('\t'))
            if len(batch) > 0:
                yield pad(batch, tokenizer, stoi)
            else:
                done= True
            
