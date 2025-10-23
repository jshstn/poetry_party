#! /usr/bin/python3
# -*- coding: utf-8 -*-
# Author: Jayeol Chun
# Date: 11/14/20 9:06 PM
"""Utility classes and functions"""
import json
import os
import random
import time
from argparse import Namespace
from typing import Iterable, List, Optional, Tuple, Union

import sacrebleu
import torch
from torch.utils.data import Dataset

import gzip



#################################### MODEL #####################################
def count_trainable_parameters(model: torch.nn.Module) -> int:
  """Counts the number of parameters in a given model whose requires_grad
  attribute is True

  Args:
    model: model to be inspected

  Returns:
    total number of parameters as int
  """
  return sum(p.numel() for p in model.parameters() if p.requires_grad)

def raw_corpus_bleu(hypotheses: Iterable[str], references: Iterable[str],
                    offset: Optional[float] = 0.01) -> float:
  """
  Simple wrapper around sacreBLEU's BLEU without tokenization and smoothing.

  from https://github.com/awslabs/sockeye/blob/master/sockeye/evaluate.py#L37

  :param hypotheses: Hypotheses stream.
  :param references: Reference stream.
  :param offset: Smoothing constant.
  :return: BLEU score as float between 0 and 1.
  """
  return sacrebleu.raw_corpus_bleu(
    hypotheses, [references], smooth_value=offset).score

##################################### MISC #####################################
def display_exec_time(begin: float, msg_prefix: str = ""):
  """Displays the script's execution time

  Args:
    begin (float): time stamp for beginning of execution
    msg_prefix (str): display message prefix
  """
  exec_time = time.time() - begin

  msg_header = "Execution Time:"
  if msg_prefix:
    msg_header = msg_prefix.rstrip() + " " + msg_header

  if exec_time > 60:
    et_m, et_s = int(exec_time / 60), int(exec_time % 60)
    print("\n%s %dm %ds" % (msg_header, et_m, et_s))
  else:
    print("\n%s %.2fs" % (msg_header, exec_time))

def display_args(args: Namespace):
  """displays all flags

  Args:
    args: command line arguments
  """
  print("***** FLAGS *****")
  for k, v in vars(args).items():
    print(f"  {k}: {v}")

def locate_state_dict_file(dir_path: str) -> Tuple[Optional[str], int]:
  """attempts to find a state_dict model parameter file within the given directory

  Args:
    dir_path: parent directory to search

  Returns:
    Tuple of located state_dict file (None if not found) and the BLEU score at
      its checkpoint
  """
  out = None

  best_bleu = -1
  for file in os.listdir(dir_path):
    filename, ext = os.path.splitext(file)
    if ext == '.pt':
      bleu_score = float(filename.split('_')[-1])
      if bleu_score > best_bleu:
        best_bleu = bleu_score

  if best_bleu > -1:
    out = 'model_{:.2f}.pt'.format(best_bleu)

  return out, best_bleu

def maybe_update_args(args: Namespace, other_args_dict: dict, ignore_flags=None) -> bool:
  """compares two commandline arguments and returns whether any important
  hyperparameter value has been updated in the current args (`args`) from the
  loaded args (`other_args_dict`) as a dict.

  `Important` hyperparameter is any that is not in IGNORE_FLAGS in consts.py

  As a side effect, hyperparameters that are updated in `args` will override
  those from `other_args_dict`

  Args:
    args: Current args Namespace
    other_args_dict: Previous args Namespace as a dict
    ignore_flags: optional list of flags to ignore

  Returns:
    whether any important hyperparameters are different in value
  """
  is_different = False

  if not ignore_flags:
    ignore_flags = ['force', 'seed', 'resume_training', 'force', 'epochs', 'eval_every',
                      'batch_size', 'learning_rate', 'teacher_forcing_ratio']

  args_dict = vars(args)
  for k, v in other_args_dict.items():
    if k in args_dict:
      cur_v = args_dict[k]

      if 'dir' in k:
        try:
          v = os.path.abspath(v)
          cur_v = os.path.abspath(cur_v)
        except TypeError:
          pass

      if v != cur_v:
        print(f"[!] Overriding `{k}` from {v} to {cur_v}")
        args.__dict__[k] = cur_v
        if k not in ignore_flags:
          is_different = True
      else:
        args.__dict__[k] = v

  return is_different

def set_seed(seed: int):
  """for replicability"""
  random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.backends.cudnn.deterministic = True

def to_device(data: Iterable[torch.tensor], device: torch.device) -> Iterable[torch.tensor]:
  """moves incoming data to the device"""
  return [x.to(device) for x in data]

def use_gpu(debug=False) -> bool:
  """whether to use GPU if possible

  Args:
    debug: whether debugging mode is on

  Returns:
    True if GPU available and not debugging mode, otherwise False
  """
  return torch.cuda.is_available() and not debug

#################################### EXPORT ####################################
def export_json(obj: dict, path: str):
  """exports a json obj at path"""
  assert type(obj) is dict

  with open(path, 'w') as f:
    json.dump(obj, f, indent=4)

def export_txt(obj: List[str], path: str, delimiter='\n'):
  """exports a txt obj joined by delimiter at path"""
  if type(obj) is list:
    obj = delimiter.join(obj)

  assert type(obj) is str

  with open(path, 'w') as f:
    f.write(obj)

##################################### LOAD #####################################

def load_txt(path, delimiter='\n') -> List[str]:
  """loads a txt obj from path, which is subsequently split by delimiter"""
  assert os.path.exists(path)
  with open(path, 'r') as f:
    out = f.read().split(delimiter)
  return out

def load_embedding(file_location, vocab=None, restrict_vocab=-1, delimiter=" "):
    '''load PAD, UNK, START, and END + the first restrict_vocab items
    in the embedding .vec file '''
    assert os.path.exists(file_location)

    stoi = {"[PAD]": 0, "[UNK]": 1, "[START]": 2, "[END]": 3}
    with gzip.open(file_location, 'rt') as f:
      vocab_l, embedding_size = f.readline().split(" ")
      vocab_l = int(vocab_l)
      embedding_size = int(embedding_size)
      embedding_tensor = torch.zeros((1, embedding_size)) #pad
      embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embedding_size)))) #unk
      embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embedding_size)))) #start
      embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embedding_size)))) #end
      for i, line in enumerate(f):
        record = line.split(delimiter)
        embedding_tensor = torch.cat((embedding_tensor, torch.tensor([[float(r) for r in record[1:]]], dtype=torch.float32)), dim=0)
        stoi[record[0]] = i + 4
        if i == restrict_vocab:
          break
      for token in vocab:
        if token not in stoi:
          stoi[token] = len(stoi)
          embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embedding_size))))

    return embedding_tensor, stoi

