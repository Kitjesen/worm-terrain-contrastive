# utils/data_preprocessing.py
# author: Hongsen Pang
# BSRL_lab
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import sys
sys.path.append('/home/bsrl/RL/WORMROBOT')
from utu.config import *

import torch

def preprocess_data(data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map, output_folder):
    X = []
    y = []
    for terrain_folder in os.listdir(data_folder):
        terrain_path = os.path.join(data_folder, terrain_folder)
        if os.path.isdir(terrain_path):
            # 获取当前文件夹的地形类型标签
            terrain_label = terrain_to_label_map[terrain_folder]

            # 遍历当前地形类型文件夹下的所有文件
            for filename in os.listdir(terrain_path):
                file_path = os.path.join(terrain_path, filename)
                print(file_path)
                # 检查是否是文件
                if os.path.isfile(file_path):
                    # 提取文件中的步态信息
                    gait_type = filename.split('_')[0]
                    # 获取步态对应的标签
                    gait_label = gait_to_label_map.get(gait_type, -1)  # 使用 -1 作为未知步态的默认标签
                    if gait_label == -1:
                        continue  # 如果步态未知，则跳过文件

                    # 加载数据
                    data = np.loadtxt(file_path, delimiter=',')
                    extracted_data = data[:, indices]
                    for i in range(0, len(extracted_data) - n_steps + 1, n_steps):
                        # 提取窗口数据
                        window = extracted_data[i:i + n_steps, :]
                        X.append(window)
                        y.append(terrain_label)
                    TT = np.array(X)
    # 转换成 NumPy 数组
    X = np.array(X)
    print(f'X shape{X.shape}')
    y = np.array(y)
    train_sizes = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    for size in train_sizes:
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
        if size < 1.0:
            X_train_size, _, y_train_size, _ = train_test_split(X_train, y_train, test_size=1 - size, random_state=42)
        else:
            X_train_size, y_train_size = X_train, y_train
        print(X_train_size.shape)
        X_train_reshaped = X_train_size.reshape(-1, X_train_size.shape[-1])
        X_val_reshaped = X_val.reshape(-1, X_val.shape[-1])
        X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
        scaler = StandardScaler().fit(X_train_reshaped)

        # 分别标准化训练集、验证集和测试集
        X_train_scaled = scaler.transform(X_train_reshaped).reshape(X_train_size.shape)
        X_val_scaled = scaler.transform(X_val_reshaped).reshape(X_val.shape)
        X_test_scaled = scaler.transform(X_test_reshaped).reshape(X_test.shape)
        # gait_labels_train = np.repeat(y_train, n_steps).reshape(-1, n_steps)
        # gait_labels_val = np.repeat(y_val, n_steps).reshape(-1, n_steps)
        # gait_labels_test = np.repeat(y_test, n_steps).reshape(-1, n_steps)

        # X_train_scaled_with_labels = np.concatenate((X_train_scaled, gait_labels_train[:, :, np.newaxis]), axis=2)
        # X_val_scaled_with_labels = np.concatenate((X_val_scaled, gait_labels_val[:, :, np.newaxis]), axis=2)
        # X_test_scaled_with_labels = np.concatenate((X_test_scaled, gait_labels_test[:, :, np.newaxis]), axis=2)

        # 转换为 PyTorch 张量
        X_train_tensor = torch.tensor(X_train_scaled).float()
        y_train_tensor = torch.tensor(y_train_size).long()
        X_val_tensor = torch.tensor(X_val_scaled).float()
        y_val_tensor = torch.tensor(y_val).long()
        X_test_tensor = torch.tensor(X_test_scaled).float()
        y_test_tensor = torch.tensor(y_test).long()

        save_path = os.path.join(output_folder, f"train_{int(size * 100)}per/")
        # 保存 NumPy 数组
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        np.save(os.path.join(save_path, 'X_train.npy'), X_train_scaled)
        np.save(os.path.join(save_path, 'y_train.npy'), y_train_size)
        np.save(os.path.join(save_path, 'X_val.npy'), X_val_scaled)
        np.save(os.path.join(save_path, 'y_val.npy'), y_val)
        np.save(os.path.join(save_path, 'X_test.npy'), X_test_scaled)
        np.save(os.path.join(save_path, 'y_test.npy'), y_test)

    # 返回包含步态标签的训练集、验证集、测试集张量以及对应的标签张量
    return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor


def preprocess_leaveGait_data(data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map, output_folder, leave_gait):
    X = []
    y = []

    X_test = []
    y_test = []

    # 初始化训练集数组
    X_train = []
    y_train = []

    for terrain_folder in os.listdir(data_folder):
        terrain_path = os.path.join(data_folder, terrain_folder)
        if os.path.isdir(terrain_path):
            # 获取当前文件夹的地形类型标签
            terrain_label = terrain_to_label_map[terrain_folder]

            # 遍历当前地形类型文件夹下的所有文件
            for filename in os.listdir(terrain_path):
                file_path = os.path.join(terrain_path, filename)
                # 检查是否是文件
                if os.path.isfile(file_path):
                    # 提取文件中的步态信息
                    gait_type = filename.split('_')[0]
                    # 获取步态对应的标签
                    gait_label = gait_to_label_map.get(gait_type, -1)
                    if gait_label == -1:
                        continue
                    if gait_type in leave_gait:
                        print(f'leave_gait {leave_gait}')
                        data = np.loadtxt(file_path, delimiter=',')
                        extracted_data = data[:, indices]
                        for i in range(0, len(extracted_data) - n_steps + 1, n_steps):
                            # 提取窗口数据
                            window = extracted_data[i:i + n_steps, :]
                            X_test.append(window)
                            y_test.append(terrain_label)
                    else:
                        data = np.loadtxt(file_path, delimiter=',')
                        extracted_data = data[:, indices]
                        for i in range(0, len(extracted_data) - n_steps + 1, n_steps):
                            # 提取窗口数据
                            window = extracted_data[i:i + n_steps, :]
                            X_train.append(window)
                            y_train.append(terrain_label)
    X_train = np.array(X_train)
    y_train = np.array(y_train)

    X_test = np.array(X_test)
    y_test = np.array(y_test)
    train_sizes = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    for size in train_sizes:
        # Train set remains untouched here, directly use X_train and y_train
        if size < 1.0:
            # Split off part of the train set if you want a smaller train set
            X_train_size, _, y_train_size, _ = train_test_split(X_train, y_train, train_size=size, random_state=42)
        else:
            X_train_size, y_train_size = X_train, y_train

        # Split a part of the test set for validation
        X_val, X_test_final, y_val, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)
        print(f"Training set shape:{X_train.shape}, Test set shape:{X_test.shape}, n_steps{n_steps}")
        print(f"Training set shape:{X_train_size.shape}, Test set shape:{X_test_final.shape}, size{size}")

        print(X_train_size.shape)
        X_train_reshaped = X_train_size.reshape(-1, X_train_size.shape[-1])
        X_val_reshaped = X_val.reshape(-1, X_val.shape[-1])
        X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
        scaler = StandardScaler().fit(X_train_reshaped)

        # 分别标准化训练集、验证集和测试集
        X_train_scaled = scaler.transform(X_train_reshaped).reshape(X_train_size.shape)
        X_val_scaled = scaler.transform(X_val_reshaped).reshape(X_val.shape)
        X_test_scaled = scaler.transform(X_test_reshaped).reshape(X_test.shape)

        X_train_tensor = torch.tensor(X_train_scaled).float()
        y_train_tensor = torch.tensor(y_train_size).long()
        X_val_tensor = torch.tensor(X_val_scaled).float()
        y_val_tensor = torch.tensor(y_val).long()
        X_test_tensor = torch.tensor(X_test_scaled).float()
        y_test_tensor = torch.tensor(y_test).long()

        save_path = os.path.join(output_folder, f"train_{int(size * 100)}per/")
        # 保存 NumPy 数组
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        np.save(os.path.join(save_path, 'X_train.npy'), X_train_scaled)
        np.save(os.path.join(save_path, 'y_train.npy'), y_train_size)
        np.save(os.path.join(save_path, 'X_val.npy'), X_val_scaled)
        np.save(os.path.join(save_path, 'y_val.npy'), y_val)
        np.save(os.path.join(save_path, 'X_test.npy'), X_test_scaled)
        np.save(os.path.join(save_path, 'y_test.npy'), y_test)

    # 返回包含步态标签的训练集、验证集、测试集张量以及对应的标签张量
    return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor


def preprocess_Eachsegment_data(data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map, output_folder):
    X = []
    y = []
    gait_labels = []


    segments_indices = [indices[i:i+8] for i in range(0, len(indices), 8)]

    # 遍历每个地形类别的文件夹
    for terrain_folder in os.listdir(data_folder):
        terrain_path = os.path.join(data_folder, terrain_folder)
        if os.path.isdir(terrain_path):
            # 获取当前文件夹的地形类型标签
            terrain_label = terrain_to_label_map[terrain_folder]

            # 遍历当前地形类型文件夹下的所有文件
            for filename in os.listdir(terrain_path):
                file_path = os.path.join(terrain_path, filename)
                print(file_path)
                # 检查是否是文件
                if os.path.isfile(file_path):
                    # 提取文件中的步态信息
                    gait_type = filename.split('_')[0]
                    # 获取步态对应的标签
                    gait_label = gait_to_label_map.get(gait_type, -1)
                    if gait_label == -1:
                        continue  # 如果步态未知，则跳过文件

                    data = np.loadtxt(file_path, delimiter=',')

                    segment_features = [data[:, seg_idx] for seg_idx in segments_indices]

                    # extracted_data = data[:, indices]
                    for i in range(0, len(segment_features[0]) - n_steps + 1, n_steps):
                        # 提取窗口数据
                        for seg in segment_features:
                            window = seg[i:i + n_steps, :]
                            # window = extracted_data[i:i + n_steps, :]
                            X.append(window)
                            y.append(terrain_label)
                            gait_labels.append(gait_label)
    # 转换成 NumPy 数组
    X = np.array(X)
    print(X.shape)
    y = np.array(y)
    print(y.shape)

    train_sizes = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    gait_labels = np.array(gait_labels)
    for size in train_sizes:
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
        if size < 1.0:
            X_train_size, _, y_train_size, _ = train_test_split(X_train, y_train, test_size=1 - size, random_state=42)
        else:
            X_train_size, y_train_size = X_train, y_train


        print(X_train_size.shape)
        X_train_reshaped = X_train_size.reshape(-1, X_train_size.shape[-1])
        X_val_reshaped = X_val.reshape(-1, X_val.shape[-1])
        X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
        scaler = StandardScaler().fit(X_train_reshaped)

        # 分别标准化训练集、验证集和测试集
        X_train_scaled = scaler.transform(X_train_reshaped).reshape(X_train_size.shape)
        X_val_scaled = scaler.transform(X_val_reshaped).reshape(X_val.shape)
        X_test_scaled = scaler.transform(X_test_reshaped).reshape(X_test.shape)
        # gait_labels_train = np.repeat(y_train, n_steps).reshape(-1, n_steps)
        # gait_labels_val = np.repeat(y_val, n_steps).reshape(-1, n_steps)
        # gait_labels_test = np.repeat(y_test, n_steps).reshape(-1, n_steps)

        # X_train_scaled_with_labels = np.concatenate((X_train_scaled, gait_labels_train[:, :, np.newaxis]), axis=2)
        # X_val_scaled_with_labels = np.concatenate((X_val_scaled, gait_labels_val[:, :, np.newaxis]), axis=2)
        # X_test_scaled_with_labels = np.concatenate((X_test_scaled, gait_labels_test[:, :, np.newaxis]), axis=2)

        # 转换为 PyTorch 张量
        X_train_tensor = torch.tensor(X_train_scaled).float()
        y_train_tensor = torch.tensor(y_train_size).long()
        X_val_tensor = torch.tensor(X_val_scaled).float()
        y_val_tensor = torch.tensor(y_val).long()
        X_test_tensor = torch.tensor(X_test_scaled).float()
        y_test_tensor = torch.tensor(y_test).long()

        save_path = os.path.join(output_folder, f"train_{int(size*100)}per/")
        # 保存 NumPy 数组
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        np.save(os.path.join(save_path, 'X_train.npy'), X_train_scaled)
        np.save(os.path.join(save_path, 'y_train.npy'), y_train_size)
        np.save(os.path.join(save_path, 'X_val.npy'), X_val_scaled)
        np.save(os.path.join(save_path, 'y_val.npy'), y_val)
        np.save(os.path.join(save_path, 'X_test.npy'), X_test_scaled)
        np.save(os.path.join(save_path, 'y_test.npy'), y_test)

    # 保存 PyTorch 张量
    # torch.save(X_train_tensor, '../data/npy/X_train_tensor.pt')
    # torch.save(y_train_tensor, '../data/npy/y_train_tensor.pt')
    # torch.save(X_val_tensor, '../data/npy/X_val_tensor.pt')
    # torch.save(y_val_tensor, '../data/npy/y_val_tensor.pt')
    # torch.save(X_test_tensor, '../data/npy/X_test_tensor.pt')
    # torch.save(y_test_tensor, '../data/npy/y_test_tensor.pt')

    # 返回包含步态标签的训练集、验证集、测试集张量以及对应的标签张量
    return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor


def preprocess_ExceptOneGait_data(data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map, output_folder, leave_gait='11100np1'):
    X = []
    y = []
    gait_labels = []

    X_test = []
    y_test = []

    # 初始化训练集数组
    X_train = []
    y_train = []

    segments_indices = [indices[i:i+8] for i in range(0, len(indices), 8)]

    # 遍历每个地形类别的文件夹
    for terrain_folder in os.listdir(data_folder):
        terrain_path = os.path.join(data_folder, terrain_folder)
        if os.path.isdir(terrain_path):
            # 获取当前文件夹的地形类型标签
            terrain_label = terrain_to_label_map[terrain_folder]

            # 遍历当前地形类型文件夹下的所有文件
            for filename in os.listdir(terrain_path):
                file_path = os.path.join(terrain_path, filename)
                # 检查是否是文件
                if os.path.isfile(file_path):
                    # 提取文件中的步态信息
                    gait_type = filename.split('_')[0]
                    # 获取步态对应的标签
                    gait_label = gait_to_label_map.get(gait_type, -1)
                    if gait_label == -1:
                        continue  # 如果步态未知，则跳过文件
                    if gait_type == leave_gait:
                        data = np.loadtxt(file_path, delimiter=',')
                        segment_features = [data[:, seg_idx] for seg_idx in segments_indices]

                        # extracted_data = data[:, indices]
                        for i in range(0, len(segment_features[0]) - n_steps + 1, n_steps):
                            # 提取窗口数据
                            for seg in segment_features:
                                window = seg[i:i + n_steps, :]
                                # window = extracted_data[i:i + n_steps, :]
                                X_test.append(window)
                                y_test.append(terrain_label)
                    else:
                        data = np.loadtxt(file_path, delimiter=',')
                        segment_features = [data[:, seg_idx] for seg_idx in segments_indices]

                        # extracted_data = data[:, indices]
                        for i in range(0, len(segment_features[0]) - n_steps + 1, n_steps):
                            # 提取窗口数据
                            for seg in segment_features:
                                window = seg[i:i + n_steps, :]
                                # window = extracted_data[i:i + n_steps, :]
                                X_train.append(window)
                                y_train.append(terrain_label)
    # Convert the training and test lists into NumPy arrays
    X_train = np.array(X_train)
    y_train = np.array(y_train)

    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # Print shapes to verify


    train_sizes = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    # No need for gait_labels array here since you've already separated the test set

    for size in train_sizes:
        # Train set remains untouched here, directly use X_train and y_train
        if size < 1.0:
            # Split off part of the train set if you want a smaller train set
            X_train_size, _, y_train_size, _ = train_test_split(X_train, y_train, train_size=size, random_state=42)
        else:
            X_train_size, y_train_size = X_train, y_train

        # Split a part of the test set for validation
        X_val, X_test_final, y_val, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)
        print(f"Training set shape:{X_train.shape}, Test set shape:{X_test.shape}, n_steps{n_steps}")
        print(f"Training set shape:{X_train_size.shape}, Test set shape:{X_test_final.shape}, size{size}")


        # Now perform scaling based on the training data
        scaler = StandardScaler().fit(X_train_size.reshape(-1, X_train_size.shape[-1]))
        X_train_scaled = scaler.transform(X_train_size.reshape(-1, X_train_size.shape[-1])).reshape(X_train_size.shape)
        X_val_scaled = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
        X_test_scaled = scaler.transform(X_test_final.reshape(-1, X_test_final.shape[-1])).reshape(X_test_final.shape)

        # Save the datasets
        save_path = os.path.join(output_folder, f"train_{int(size * 100)}per/")
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        np.save(os.path.join(save_path, 'X_train.npy'), X_train_scaled)
        np.save(os.path.join(save_path, 'y_train.npy'), y_train_size)
        np.save(os.path.join(save_path, 'X_val.npy'), X_val_scaled)
        np.save(os.path.join(save_path, 'y_val.npy'), y_val)
        np.save(os.path.join(save_path, 'X_test.npy'), X_test_scaled)
        np.save(os.path.join(save_path, 'y_test.npy'), y_test_final)

        # Convert the NumPy arrays to PyTorch tensors
        X_train_tensor = torch.tensor(X_train_scaled).float()
        y_train_tensor = torch.tensor(y_train_size).long()
        X_val_tensor = torch.tensor(X_val_scaled).float()
        y_val_tensor = torch.tensor(y_val).long()
        X_test_tensor = torch.tensor(X_test_scaled).float()
        y_test_tensor = torch.tensor(y_test_final).long()

    # Return the tensors
    return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor

if __name__ == '__main__':
    n_steps_options = [100, 50, 25, 10, 5]
    data_folder = "/home/bsrl/RL/WORMROBOT/data"

    for n_steps in n_steps_options:
        print(n_steps)
        output_folder = os.path.join("/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/leave/11110np1", f"window_{n_steps}")
        os.makedirs(output_folder, exist_ok=True)  # 创建目录（如果不存在）
        X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor = preprocess_leaveGait_data(
            data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map, output_folder,leave_gait=['11110np1']
        )

        # X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor = preprocess_data(
        #     data_folder, n_steps, indices, terrain_to_label_map, gait_to_label_map
        # )