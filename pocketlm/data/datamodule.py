
import os
import math
import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm

class PackedTextDataset(Dataset):
    """Packs the entire tokenized corpus into contiguous blocks of seq_len tokens.
       Last block is dropped if not full; this is fine for simplicity.
    """
    def __init__(self, text_path: str, sp_model_path: str, seq_len: int):
        assert os.path.exists(text_path), f"Missing {text_path}"
        assert os.path.exists(sp_model_path), f"Missing {sp_model_path}"
        self.seq_len = seq_len
        self.sp = spm.SentencePieceProcessor(model_file=sp_model_path)
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
        ids = self.sp.encode(text, out_type=int)
        # add BOS for stability
        bos_id = self.sp.bos_id() if self.sp.bos_id() != -1 else self.sp.piece_to_id("<s>") if self.sp.piece_to_id("<s>") != -1 else None
        if bos_id is not None:
            ids = [bos_id] + ids
        self.ids = torch.tensor(ids, dtype=torch.long)

        n_blocks = (len(self.ids) - 1) // self.seq_len
        self.n_blocks = n_blocks

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        x = self.ids[start:end]
        y = self.ids[start+1:end+1]
        return x, y

def create_loader(text_path, sp_model_path, seq_len, batch_tokens, shuffle=True, num_workers=0):
    ds = PackedTextDataset(text_path, sp_model_path, seq_len)
    # derive batch_size by approximate tokens per batch
    bs = max(1, batch_tokens // seq_len)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=num_workers, drop_last=True)
