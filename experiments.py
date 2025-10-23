# Author: James Shatalov-Stein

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

import gzip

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

class LanguageModel(nn.Module):

    def __init__(self, vocab=None, decoder='regular', embed_dim=300, hidden_dim=200, num_layers=1, dropout=0, embedding_file=None, is_attentional=True,):
        super(LanguageModel, self).__init__()
        if embedding_file:
            weights, stoi = utili.load_embedding(embedding_file, vocab=vocab, restrict_vocab=10000, delimiter=" ")
            self.vocab_size = len(stoi)
        elif vocab:
            vocab.remove("[START]")
            vocab.remove("[END]")
            self.vocab_size = len(vocab) + 4
            stoi = {token: i + 4 for i, token in enumerate(vocab)}
            stoi["[PAD]"]= 0
            stoi["[UNK]"]= 1
            stoi["[START]"]= 2
            stoi["[END]"]= 3
            embedding_tensor = torch.zeros((1, embed_dim)) #pad
            embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embed_dim)))) #unk
            embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embed_dim)))) #start
            embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embed_dim)))) #end
            for item in vocab:
                embedding_tensor = torch.cat((embedding_tensor, torch.rand((1, embed_dim))))
                weights = embedding_tensor

        self.encoder = Encoder(self.vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_layers=num_layers, weights=weights ,dropout=dropout)

        if decoder == 'regular':
            self.decoder = Decoder(self.vocab_size, embed_dim, hidden_dim=hidden_dim*2, dropout=dropout, num_layers=num_layers)
        elif decoder == 'additive':
            self.decoder = BahdanauAttentionDecoder(self.vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim*2, num_layers=num_layers, dropout=dropout)
        self.is_attentional = is_attentional
        self.bos_idx = 2
        self.eos_idx = 3
        self.stoi = stoi
        mid_itos = {item: key for key,item in self.stoi.items()}

        self.itos = []
        for x in range(len(mid_itos)):
            self.itos.append(mid_itos.get(x))
            if mid_itos.get(x) is None:
                print(x)

        print(len(self.stoi))
        print(len(self.itos))


    def forward(self, x, y=None, max_y=40, mask=None, teacher_forcing=False):

        batch_size = x.shape[0]

        ### encoder step
        encoder_outputs, state = self.encoder(x)

        ### deocder setup
        input_ = tensor([[self.bos_idx]], dtype=long)
        input_ = input_.repeat(batch_size, 1)

        ### decoder iteration
        outputs = zeros(max_y, batch_size, self.vocab_size)

        #state concatenation
        state = (cat((state[0][0, :, :], state[0][1, :, :]), dim=1).unsqueeze(dim=0), cat((state[1][0, :, :], state[1][1, :, :]), dim=1).unsqueeze(dim=0))

        # loop below iterates `y_len` - 1 times -> outputs[-1] will remain zero vectors
        # but regardless, outputs[-1] should be ignored since it's decoder's output
        # from padding or from EOS, which are both meaningless
        done = [False for _ in range(batch_size)]
        j = 0
        while j < max_y and False in done:

          # output: (`batch_size`, 1, `vocab_size`)
            if self.is_attentional:
                output, state = self.decoder(input_, state, encoder_outputs, mask)
            else:
                output, state = self.decoder(input_, state)
            outputs[j] = transpose(output, 0, 1) # (1, `batch_size`, `vocab_size`)
            j += 1
            result = output.argmax(-1)
            for i, value in enumerate(result):
                if value == self.eos_idx:
                    done[i] = True

            # input_: (`batch_size`, 1)
            if teacher_forcing and j < y.shape[1]:
                input_ = y[:,j].contiguous().view(-1, 1)
            else:
                input_ = output.argmax(-1)


        # (`batch_size`, `seq_len`, `hidden_dim`)
        outputs = outputs.permute(1, 0, 2)

        return outputs, state

def tokenizer(string_friend):
    x = ng.tokenize(string_friend)
    return ['[START]'] + x + ['[END]']

def train(args: argparse.Namespace):
  """main training function"""

  ### setup
  # utils.set_seed(args.seed)
  # device = torch.device('cuda' if utils.use_gpu() else 'cpu')
  # print("Using device:", device)

  # string formatter for model state dict filename
  model_path_template = os.path.join(args.model_dir, 'model_{:.2f}.pt')

  ### load raw poems
  if not os.path.exists(args.model_dir + os.sep + "train.txt") or not os.path.exists(args.model_dir + os.sep + "val.txt"):
    train_raw, val_raw, vocab = load_poems(dir=args.data_dir, tokenizer=tokenizer)
    dump_poems(args.model_dir + os.sep + "train.txt", train_raw)
    dump_poems(args.model_dir + os.sep + "val.txt", val_raw)
    import pickle
    with open(args.model_dir + os.sep + "vocab.txt", 'wb') as t:
        pickle.dump(vocab, t)
    del train_raw
    del val_raw
  else:
      import pickle
      with open(args.model_dir + os.sep + "vocab.txt", 'rb') as t:
          vocab = pickle.load(t)

  ### model init
  if args.decoder == 'regular':
      net = LanguageModel(decoder=args.decoder)
  else:
      net = LanguageModel(vocab=vocab, decoder=args.decoder, embedding_file=args.embed_file, is_attentional=True, hidden_dim=args.hidden_dim)

  # maybe resume training by loading from previous checkpoint
  model_pt_file, prev_best_bleu = locate_state_dict_file(args.model_dir)
  if args.resume_training and model_pt_file:
      model_pt_path = os.path.join(args.model_dir, model_pt_file)
      print(f"Resume training with BLEU score {prev_best_bleu} from {model_pt_path}")
      net.load_state_dict(load(model_pt_path))
  else:
      if args.resume_training:
          print("[!] unable to find previous checkpoint, begin training from scratch")
      net.decoder.xavier_init_weights()
  # net = net.to(device)

  ### loss and optimizer
  criterion = nn.CrossEntropyLoss(ignore_index=0)
  optimizer = optim.Adam(net.parameters(), lr=args.learning_rate)

  print("\nBegin Training..")
  best_bleu = 0. if prev_best_bleu < 0 else prev_best_bleu
  for i in range(args.epochs):
    epoch_loss = 0

    num_correct = 0
    num_tokens = 0

    net.train()
    for batch in tqdm.tqdm(batchify(args.model_dir + os.sep + "train.txt", batch_size=args.batch_size, tokenizer=tokenizer, stoi=net.stoi), desc=f'[Training {i+1}/{args.epochs}]'):
      sents, golds, max_x, max_y = batch

      # same shape as sents
      attn_mask = sents== 0

      # (`batch_size`, `tgt_seq_len`, `vocab_size`) where `tgt_seq_len` is the
      # number of all non-PAD tokens. Hence it includes <bos> and <eos>. Note,
      # however, that `tree_lengths` is the number of all non-PAD and non-BOS
      # tokens. So `tree_lengths` = `tgt_seq_len` - 1.
      if args.teacher_forcing:
          output, _ = net(sents, y=golds, max_y=max_y, mask=attn_mask, teacher_forcing=args.teacher_forcing)
      else:
          output, _ = net(sents, max_y=max_y, mask=attn_mask, teacher_forcing=args.teacher_forcing)

      ### loss
      # (`batch_size` * `tgt_seq_len` - 1, `vocab_size`), -1 excludes last timestep prediction
      output_ = output[:,:-1].contiguous().view(-1, output.size(-1))
      # (`batch_size` * `tgt_seq_len` - 1), -1 excludes <bos>
      golds_ = golds[:,1:].contiguous().view(-1)  # exclude bos
      loss = criterion(output_, golds_)

      ### token-level accuracy
      output_ = torch.softmax(output_, dim=1)
      preds = output_.argmax(-1)  # (`batch_size` * `tgt_seq_len` - 1)
      num_correct += (preds==golds_).masked_fill_(golds_==0, False).sum().item()
      num_tokens += golds_.shape[0] # includes <eos>

      ### optimizer step
      optimizer.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(net.parameters(), 1)
      optimizer.step()

      epoch_loss += loss.item()

    acc = (num_correct / num_tokens) * 100
    print(' Training Loss: {:.2f} Token-level Accuracy: {:.2f}%'.format(epoch_loss, acc))

    ### eval
    if (i+1) % 1 == 0:
      dev_loss = 0
      dev_num_correct = 0
      dev_num_tokens = 0
      dev_preds = []

      net.eval()
      for batch in tqdm.tqdm(batchify(args.model_dir + os.sep + "val.txt", batch_size=args.batch_size, tokenizer=tokenizer, stoi=net.stoi), desc=f'[Dev Eval]'):
        sents, golds, max_x, max_y = batch

        # same shape as sents
        attn_mask = sents== 0

        # (`batch_size`, `tgt_seq_len`, `vocab_size`)
        output, _ = net(sents, y=golds, max_y=max_y, mask=attn_mask, teacher_forcing=False)

        # (`batch_size` * `tgt_seq_len`-1, `vocab_size`)
        output_ = output[:,:-1].contiguous().view(-1, output.size(-1))
      # (`batch_size` * `tgt_seq_len` - 1), -1 excludes <bos>
        golds_ = golds[:,1:].contiguous().view(-1)  # exclude bos
        loss = criterion(output_, golds_)
        dev_loss += loss.item()

        ### token-level accuracy
        preds = output_.argmax(-1)
        dev_num_correct += (preds==golds_).masked_fill_(golds_==0, False).sum().item()
        dev_num_tokens += golds_.shape[0]

        # (`batch_size`, `tgt_seq_len`)
        output_argmax = output.argmax(-1)
        for output_argmax_, length in zip(output_argmax.tolist(), [output_argmax.shape[1]]*len(output_argmax.tolist())):
          output_pred = output_argmax_ # -1 to discard <eos>
          dev_preds.append(output_pred)

      dev_acc = (dev_num_correct / dev_num_tokens) * 100

      dev_preds_str = [' '.join(net.itos[tok] for tok in dev_pred)
                       for dev_pred in dev_preds]
      with open(args.model_dir + os.sep + "val.txt", 'rt') as val_raw:
          bleu = utili.raw_corpus_bleu(dev_preds_str, [item.strip() for item in val_raw])

      msg = ' Dev Loss: {:.3f} | Dev Token-level Accuracy: {:.2f}%'.format(dev_loss, dev_acc)
      msg += ' | Dev BLEU: {:.2f} (Current Best BLEU: {:.2f})'.format(bleu, best_bleu)
      print(msg)

      if dev_acc >= best_bleu:
        print("[UPDATE] Best token accuracy ({:.2f} > {:.2f}) => Saving model params..".format(dev_acc, best_bleu))
        dev_preds_path = os.path.join(args.model_dir, 'dev_preds.txt')
        print("Exporting dev predictions at", dev_preds_path)
        utili.export_txt(dev_preds_str, dev_preds_path)
        try: # attempt to delete prvious checkpoint
          os.remove(model_path_template.format(best_bleu))
        except FileNotFoundError:
          pass
        best_bleu = dev_acc

        # export model state dict
        save(net.state_dict(), model_path_template.format(best_bleu))

      ### sample prediction from last dev batch
      sample_idx = random.randint(0, len(sents)-1)
      sample_sent = sents[sample_idx].tolist() # includes <eos>
      sample_sent_str = ' '.join([net.itos[g] for g in sample_sent])
      msg = f"\nSample Dev Prediction:\n [SENT] {sample_sent_str}"

      sample_gold = golds[sample_idx].tolist() # offset by 1
      sample_gold = [net.itos[g] for g in sample_gold]
      sample_gold_str = " ".join(sample_gold)
      msg += f"\n [GOLD] {sample_gold_str}"

      sample_pred = output[sample_idx].argmax(-1).tolist() # includes <eos>
      sample_pred = ["[START]"] + [net.itos[g] for g in sample_pred]
      sample_pred_str = " ".join(sample_pred)
      msg += f"\n [PRED] {sample_pred_str}"

      sample_bleu = utili.raw_corpus_bleu([sample_pred_str], [sample_gold_str])
      sample_correct = sum(p==t for p,t in zip(sample_pred, sample_gold))
      sample_acc = sample_correct / len(sample_pred)
      msg += "\n [SCORE] BLEU {:.2f} | ACC: {:.2f} | LENGTH {} toks".format(sample_bleu, sample_acc, len(sample_pred))

      print(msg)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', default='models')
    parser.add_argument('data_dir', default="toy_data")
    parser.add_argument('--embed-file', default="embedding/cc.ru.300.vec.gz") #)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--hidden-dim', type=int, default=200)
    parser.add_argument('--learning-rate', '-lr', type=float, default=0.01)
    parser.add_argument('--epochs', '-e', default=10, type=int)
    parser.add_argument('--resume-training', '-r', action='store_true')
    parser.add_argument('--decoder', '-d', default='additive')
    parser.add_argument('--teacher-forcing', '-tf', action='store_true')
    parser.add_argument('--unfreeze-embeddings', '-uf', action='store_true')
    args = parser.parse_args( ["models", "data/clean_poems", "-tf", "-e", "15"])
    train(args)
#TODO:
#feature engineer? esp PoS from rosette
#don't count pad for loss calculations
#dont count pad for token accuracy or anything
