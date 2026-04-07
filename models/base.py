import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout=0.0):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # This part is used to match the dimensionality of the input and the output
            # so they can be added together in case their shapes are different.
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU()
            )

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)
        
        return out
class RES_base_Model(nn.Module):
    def __init__(self, configs):
        super(RES_base_Model, self).__init__()
        
        self.res_block1 = ResidualBlock(
            configs.input_channels, 32, kernel_size=configs.kernel_size, 
            stride=1, padding=configs.kernel_size // 2, dropout=configs.dropout
        )
        self.res_block2 = ResidualBlock(
            32, 64, kernel_size=configs.kernel_size, 
            stride=1, padding=configs.kernel_size // 2
        )
        self.res_block3 = ResidualBlock(
            64, configs.final_out_channels, kernel_size=configs.kernel_size, 
            stride=1, padding=configs.kernel_size // 2
        )

        self.logits = nn.Linear(configs.final_out_channels * configs.features_len, configs.num_classes)

    def forward(self, x):
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)

        x_flat = x.view(x.shape[0], -1)
        logits = self.logits(x_flat)
        return logits, x

# 
# 
class CNN_base_Model(nn.Module):
    def __init__(self, configs):
        super(CNN_base_Model, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(configs.input_channels, 32, kernel_size=configs.kernel_size,
                      stride=1, bias=False, padding=configs.kernel_size // 2),
            nn.BatchNorm1d(32),
            nn.ReLU(),  
            nn.Dropout(configs.dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=configs.kernel_size, stride=1, bias=False, padding=configs.kernel_size // 2),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, configs.final_out_channels, kernel_size=configs.kernel_size, stride=1, bias=False, padding=configs.kernel_size // 2),
            nn.BatchNorm1d(configs.final_out_channels),
            nn.ReLU()
        )

        self.logits = nn.Linear(configs.final_out_channels * configs.features_len, configs.num_classes)

    def forward(self, x_in):
        x = self.conv_block1(x_in)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        x_flat = x.view(x.shape[0], -1)
        logits = self.logits(x_flat)
        return logits, x
#)e))e)

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        res = self.downsample(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        return self.relu(x + res)


class TCN_base_Model(nn.Module):
    def __init__(self, configs):
        super(TCN_base_Model, self).__init__()
        self.configs = configs

        # Define the TCN blocks with increasing channel size according to the configs
        self.tcn_block1 = TemporalBlock(configs.input_channels, 32, configs.kernel_size, stride=1, dilation=1, padding=(configs.kernel_size - 1) // 2, dropout=configs.dropout)
        self.tcn_block2 = TemporalBlock(32, 64, configs.kernel_size, stride=1, dilation=2, padding=(configs.kernel_size - 1), dropout=configs.dropout)
        self.tcn_block3 = TemporalBlock(64, 256, configs.kernel_size, stride=1, dilation=4, padding=(configs.kernel_size - 1) * 2, dropout=configs.dropout)

        # Final linear layer
        self.logits = nn.Linear(256 * configs.features_len, configs.num_classes)

    def forward(self, x):
        x = self.tcn_block1(x)
        x = self.tcn_block2(x)
        x = self.tcn_block3(x)

        # Flatten the output for the final linear layer
        x_flat = x.view(x.shape[0], -1)
        logits = self.logits(x_flat)

        return logits, x























