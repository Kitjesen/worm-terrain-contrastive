# custom_dataset.py
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, features, labels, length):
        # 假设 features 的形状是 [samples, channels, timesteps, features]
        self.features = features
        self.labels = labels
        self.length = length
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        feature = self.features[index, :, :, :self.length]  # 如果只有一个通道，去掉通道维度
        label = self.labels[index]
        return feature, label
