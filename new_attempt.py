from torch import zeros, tensor, long, save, load, cat, transpose
import torch.nn as nn
import torch.optim as optim
import random
import os
from typing import Tuple, Optional
from seq2seq import Decoder, BahdanauAttentionDecoder, Encoder
import argparse
import tqdm

import utili
from prep_data import load_poems, dump_poems, batchify
from ngram_model import Ngram_model as ng
import torch

class Encoder(nn.Module):
    pass
