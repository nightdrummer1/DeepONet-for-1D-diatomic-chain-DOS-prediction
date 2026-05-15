import numpy as np
from pathlib import Path
import sys
import torch
from scipy.sparse.linalg import eigen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import physics.make_one_d_tie as phy

from torch.utils.data import Dataset


def get_sample(times, atom_num,bin_num):
    sample_lst = []
    for _ in range(times):
        dynamic_matrix, m_l = phy.get_mech_matrix(atom_num, k=[1] * atom_num)
        w = phy.find_w(dynamic_matrix)
        omega_centers,dos = phy.get_dos(w, bin_num)
        sample_lst.append((m_l, omega_centers , dos))
    return sample_lst

class DeepONetDataset(Dataset):
    def __init__(self, raw_data):
        self.samples = []
        for m, w, dos in raw_data:
            for idx, omega in enumerate(w):
                self.samples.append((m, omega, dos[idx]))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, i):
        m, omega, d = self.samples[i]
        return  (torch.tensor(m, dtype=torch.float32),
                torch.tensor([omega], dtype=torch.float32),
                torch.tensor([d], dtype=torch.float32))

if __name__ == '__main__':
    raw_data = get_sample(times=10,atom_num=32,bin_num=50)
    dataset = DeepONetDataset(raw_data)
    print(list(dataset[0]))
