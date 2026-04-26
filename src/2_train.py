#import libraries and frameworks
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

#config
data_dir = Path('data')
checkpoint = Path('best_model.pth')
log_file = Path('training_log.csv')

batch_size = 32
num_workers = 4 #parallel data loading
lr_head = 1e-3
lr_full = 1e-4
max_epochs_s1 = 5
max_epochs_s2 = 15
seed = 42

#check for gpu
torch.manual_seed(seed)
device = ("cuda" if torch.cuda_is_available() else "mps" if torch.backends.mps.is_available() else "cpu") #mps is apple silicon chip
print(f"Using device: {device}")