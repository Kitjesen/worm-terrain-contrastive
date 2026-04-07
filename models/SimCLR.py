import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import Seq_Transformer

class simclr(nn.Module):
    def __init__(self, configs, device):
        super(simclr, self).__init__()

        self.projection_head = nn.Sequential(
            nn.Linear(configs.final_out_channels * configs.features_len, configs.final_out_channels // 2),
            nn.BatchNorm1d(configs.final_out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(configs.final_out_channels // 2, configs.final_out_channels // 4),
        )
        # self.contrastive_loss = NTXentLoss(device, hparams["batch_size"], 0.2, True)

    def forward(self, z_aug1, z_aug2):
        z_aug1 = z_aug1.transpose(1, 2)
        z_aug2 = z_aug2.transpose(1, 2)
        # print("z_aug1 shape:", z_aug1.shape)  # 打印 z_aug1 的形状
        z_aug1 = z_aug1.reshape(z_aug1.shape[0], -1)
        z_aug2 = z_aug2.reshape(z_aug2.shape[0], -1)

        z1 = self.projection_head(z_aug1)

        z2 = self.projection_head(z_aug2)

        # normalize projection feature vectors
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        return z1, z2