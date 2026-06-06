import os
import torch
import unicodedata
from pathlib import Path
from torch.utils.data import Dataset
from utils import ALLOWED_CHARACTERS, N_LETTERS

def unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
        and c in ALLOWED_CHARACTERS
    )

def letter_to_index(letter):
    index = ALLOWED_CHARACTERS.find(letter)
    if index == -1:
        return ALLOWED_CHARACTERS.find('_')
    return index

def line_to_tensor(line):
    """
    Converts a line into a (line_length, 1, n_letters) tensor.
    The 1 is for batch size (required by nn.RNN if batch_first=False).
    """
    tensor = torch.zeros(len(line), 1, N_LETTERS)
    for li, letter in enumerate(line):
        tensor[li][0][letter_to_index(letter)] = 1
    return tensor

class NamesDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.names = []
        self.labels = []
        
        # Get all .txt files in the directory
        file_paths = list(self.data_dir.glob("*.txt"))
        if not file_paths:
            raise FileNotFoundError(f"No .txt files found in {data_dir}")
            
        self.labels_uniq = sorted([f.stem for f in file_paths])
        self.label_to_idx = {label: i for i, label in enumerate(self.labels_uniq)}

        for file_path in file_paths:
            label = file_path.stem
            with open(file_path, encoding='utf-8') as f:
                lines = f.read().strip().split('\n')
                for name in lines:
                    ascii_name = unicode_to_ascii(name)
                    if ascii_name:
                        self.names.append(ascii_name)
                        self.labels.append(self.label_to_idx[label])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        label_idx = self.labels[idx]
        
        # Convert to tensor on the fly to save memory
        name_tensor = line_to_tensor(name)
        label_tensor = torch.tensor(label_idx, dtype=torch.long)
        
        return name_tensor, label_tensor, name, self.labels_uniq[label_idx]