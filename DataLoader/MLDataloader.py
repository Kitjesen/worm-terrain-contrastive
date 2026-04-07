import numpy as np
from sklearn.model_selection import train_test_split
import os

def load_and_process_data(data_path, num_features):
    """
    加载和处理数据集。
    :param data_path: 数据集的路径。
    :param num_features: 要使用的特征数量。
    :return: 处理后的训练集和测试集。
    """
    # 加载数据
    train_x = np.load(os.path.join(data_path, 'X_train.npy'))
    train_y = np.load(os.path.join(data_path, 'y_train.npy'))
    test_x = np.load(os.path.join(data_path, 'X_test.npy'))
    test_y = np.load(os.path.join(data_path, 'y_test.npy'))
    # 数据处理
    X_train = train_x[:, :, :num_features].reshape(train_x.shape[0], -1)
    X_test = test_x[:, :, :num_features].reshape(test_x.shape[0], -1)

    return X_train, train_y, X_test, test_y
