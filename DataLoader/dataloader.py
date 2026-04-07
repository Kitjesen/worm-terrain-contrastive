import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from utu.utils import _logger
from .augmentations import DataTransform


class Load_Dataset(Dataset):
    # Initialize your data, download, etc.
    def __init__(self, x_data, y_data, config, training_mode):
        super(Load_Dataset, self).__init__()
        print(x_data.shape)
        self.x_data = x_data.permute(0, 2, 1)
        # print(self.x_data.shape)
        self.y_data = y_data
        self.training_mode = training_mode
        self.len = x_data.shape[0]
        if training_mode in ["self_supervised", "SupCon"]:
            self.aug1, self.aug2 = DataTransform(self.x_data, config)

    def __getitem__(self, index):
        if self.training_mode == "self_supervised" or self.training_mode == "SupCon":
            return self.x_data[index], self.y_data[index], self.aug1[index], self.aug2[index]
        else:
            return self.x_data[index], self.y_data[index], self.x_data[index], self.x_data[index]

    def __len__(self):
        return self.len


def data_generator(data_path, configs, training_mode, number):
    batch_size = configs.batch_size

    train_x = torch.from_numpy(np.load(os.path.join(data_path, 'X_train.npy'))).float()
    train_y = torch.from_numpy(np.load(os.path.join(data_path, 'y_train.npy'))).long()
    test_x = torch.from_numpy(np.load(os.path.join(data_path, 'X_test.npy'))).float()
    test_y = torch.from_numpy(np.load(os.path.join(data_path, 'y_test.npy'))).long()
    val_x = torch.from_numpy(np.load(os.path.join(data_path, 'X_val.npy'))).float()
    val_y = torch.from_numpy(np.load(os.path.join(data_path, 'y_val.npy'))).long()

    train_dataset = Load_Dataset(train_x, train_y, configs, training_mode)
    valid_dataset = Load_Dataset(val_x, val_y, configs, training_mode)
    test_dataset = Load_Dataset(test_x, test_y, configs, training_mode)

    if train_dataset.__len__() < batch_size:
        batch_size = 16
    if "_1p" in training_mode:
        if number == 100:
            train_x, train_y = train_x, train_y
        else:
            train_x, _, train_y, _ = train_test_split(train_x, train_y, test_size= number / 100, random_state=42)
    if training_mode == 'SupCon':
        train_dataset = torch.load(os.path.join(data_path, r"pseudo_train_data.pt"))
        train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size,
                                                   shuffle=True, drop_last=configs.drop_last, num_workers=3)
    else:
        sub_train_dataset = Load_Dataset(train_x, train_y, configs, training_mode)
        train_loader = torch.utils.data.DataLoader(dataset=sub_train_dataset, batch_size=batch_size,
                                                   shuffle=True, drop_last=configs.drop_last, num_workers=3)
    valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset, batch_size=batch_size,
                                               shuffle=False, drop_last=configs.drop_last, num_workers=3)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size,
                                              shuffle=False, drop_last=False, num_workers=0)

    return train_loader, valid_loader, test_loader