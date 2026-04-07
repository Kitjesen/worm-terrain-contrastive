import numpy as np
import torch
import torch.nn as nn

from .attention import Seq_Transformer

class cpc(nn.Module):
    def __init__(self, configs, device):
        super(cpc, self).__init__()

        self.num_channels = 128
        self.hid_dim = 128
        self.timestep = 2
        self.Wk = nn.ModuleList([nn.Linear(self.hid_dim, self.num_channels) for _ in range(self.timestep)])
        self.lsoftmax = nn.LogSoftmax()
        self.device = device

        self.lstm = nn.LSTM(self.num_channels, self.hid_dim, bidirectional=False, batch_first=True)

    def forward(self, z_aug1):
        # print("z_aug1 shape:", z_aug1.shape)  # 打印 z_aug1 的形状
        seq_len = z_aug1.shape[2]
        z_aug1 = z_aug1.transpose(1, 2)

        batch = z_aug1.shape[0]
        t_samples = torch.randint(seq_len - self.timestep, size=(1,)).long().to(self.device)  # randomly pick time stamps

        loss = 0  # average over timestep and batch
        encode_samples = torch.empty((self.timestep, batch, self.num_channels)).float().to(self.device)

        for i in np.arange(1, self.timestep + 1):
            encode_samples[i - 1] = z_aug1[:, t_samples + i, :].view(batch, self.num_channels)
        forward_seq = z_aug1[:, :t_samples + 1, :]

        output1, _ = self.lstm(forward_seq)
        c_t = output1[:, t_samples, :].view(batch, self.hid_dim)
        pred = torch.empty((self.timestep, batch, self.num_channels)).float().to(self.device)
        for i in np.arange(0, self.timestep):
            linear = self.Wk[i]
            pred[i] = linear(c_t)
        for i in np.arange(0, self.timestep):
            total = torch.mm(encode_samples[i], torch.transpose(pred[i], 0, 1))
            loss += torch.sum(torch.diag(self.lsoftmax(total)))
        loss /= -1. * batch * self.timestep
        return loss
