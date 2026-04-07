# train_model.py
# author: Hongsen Pang
# BSRL_lab
import json
from collections import Counter
import argparse
import os
import sys
sys.path.append('/home/bsrl/RL/WORMROBOT/utu')
sys.path.append('/home/bsrl/RL/WORMROBOT')

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import time
from config import n_steps_options
from custom_dataset import CustomDataset

terr_labels = ['sand', 'wooden', 'carpet', 'grass', 'gravel']

def load_data_and_create_loaders(data_dir, length, batch_size=256):
    # Load the data
    train_x = torch.from_numpy(np.load(os.path.join(data_dir, 'X_train.npy'))).float().unsqueeze(1)
    train_y = torch.from_numpy(np.load(os.path.join(data_dir, 'y_train.npy'))).long()
    test_x = torch.from_numpy(np.load(os.path.join(data_dir, 'X_test.npy'))).float().unsqueeze(1)
    test_y = torch.from_numpy(np.load(os.path.join(data_dir, 'y_test.npy'))).long()
    val_x = torch.from_numpy(np.load(os.path.join(data_dir, 'X_val.npy'))).float().unsqueeze(1)
    val_y = torch.from_numpy(np.load(os.path.join(data_dir, 'y_val.npy'))).long()

    # Create datasets
    train_dataset = CustomDataset(train_x, train_y, length)
    test_dataset = CustomDataset(test_x, test_y, length)
    val_dataset = CustomDataset(val_x, val_y, length)

    # Create data loaders
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, val_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN(nn.Module):
    def __init__(self, num_classes, inputsize):
        super(CNN, self).__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(inputsize, 128)  # Adjust input_size according to your data
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, self.num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x



def train_epoch(model, data_loader, criterion, optimizer, epoch, log_file):
    model.train()
    total_loss = 0
    for features, labels in data_loader:  # 忽略 additional_info
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(data_loader)
    print(f'Training loss: {avg_loss:.4f}')
    log_file.write(f'Epoch {epoch}, Training loss: {avg_loss:.4f} ')


def validate_model(model, data_loader, criterion, device, epoch, log_file):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    with torch.no_grad():
        for features, labels in data_loader:  # 忽略 additional_info
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct_predictions += (predicted == labels).sum().item()

    avg_loss = total_loss / len(data_loader)
    accuracy = correct_predictions / len(data_loader.dataset)
    print(f'Validation loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}')
    log_file.write(f'Validation loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}\n')


def evaluate_model(model, data_loader, device, log_dir):
    model.eval()  # Set the model to evaluation mode
    all_predictions = []
    all_labels = []

    with torch.no_grad():  # No need to track gradients for evaluation
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, predictions = torch.max(outputs, 1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    # Compute the confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    # Compute the classification report
    cr = classification_report(all_labels, all_predictions, labels = [0, 1, 2, 3, 4], target_names = terr_labels, digits=4, zero_division=0)
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # Return the computed metrics
    return cm_percentage, cr

def save_metrics_and_plots(cm, cr, log_dir):
    # Save classification report

    report_file = os.path.join(log_dir, 'classification_report.txt')
    with open(report_file, 'w') as f:
        f.write(cr)
    # Save confusion matrix plot
    matplotlib.rc('font', family='Arial', size=10)
    plt.figure(figsize=(5, 4), dpi=300)
    sns.heatmap(cm, annot=True, fmt='.2%', cmap='Blues', xticklabels=terr_labels,
                yticklabels=terr_labels, cbar=False)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.savefig(os.path.join(log_dir, 'confusion_matrix.png'))
    plt.close()


def train_and_evaluate(length, model, criterion, optimizer, scheduler, epochs, log_dir, subfolder_path):
    train_loader, test_loader, val_loader = load_data_and_create_loaders(subfolder_path ,length)
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(log_dir, current_time)
    os.makedirs(log_dir, exist_ok=True)
    # Create log directory if it doesn't exist
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_file_path = os.path.join(log_dir, 'training_log.txt')
    with open(log_file_path, 'w') as log_file:
        for epoch in range(epochs):
            print(f'Epoch {epoch + 1}/{epochs}')
            train_epoch(model, train_loader, criterion, optimizer, epoch , log_file)
            # Validation
            validate_model(model, val_loader, criterion, device, epoch, log_file)
            # Scheduler step (if using learning rate decay)
            scheduler.step()

    # After training is complete, evaluate on test set
        final_cm, final_cr = evaluate_model(model, test_loader, device, log_file)
        save_metrics_and_plots(final_cm, final_cr, log_dir)


    # Save the final model
    torch.save(model.state_dict(), os.path.join(log_dir, 'model.pth'))

    return final_cm, final_cr


epochs = 200

if __name__ == '__main__':
    # 使用函数
    data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_EachSeg/npy'
    log_dir = '/home/bsrl/RL/WORMROBOT/log/CNN'
    length = 8
    subfolders = os.listdir(data_path)
    print(subfolders)
    for step in n_steps_options:
        print(f"\n Processing  step {step} length...")
        dir_sub = os.path.join(data_path, f"window_{step}")
        subfolders = os.listdir(dir_sub)
        for subfolder in subfolders:
            # if subfolder in ['train_10per', 'train_100per', 'train_5per', 'train_50per', 'train_25per']:
                # continue
            print(f"Now Processing subfolder {subfolder}")
            subfolder_path = os.path.join(dir_sub, subfolder)
            log_dir_path = os.path.join(log_dir, f"window_{step}", subfolder)
            # Calculate input_size based on the step
            input_size = step * length * 128
            model = CNN(num_classes = 5, inputsize = input_size).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=5e-4)
            scheduler = StepLR(optimizer, step_size=50, gamma=0.5)
            # train_and_evaluate(length, model, criterion, optimizer, scheduler, epochs, log_dir_path, subfolder_path)
            train_loader, test_loader, val_loader = load_data_and_create_loaders(subfolder_path ,length)
            latest_timestamp = max([os.path.join(log_dir_path, d) for d in os.listdir(log_dir_path)], key=os.path.getmtime)

            model.load_state_dict(torch.load(latest_timestamp +'/model.pth'))
            model.eval()
            test_iter = iter(test_loader)
            single_test_features, single_test_labels = next(test_iter)
            single_test_features, single_test_labels = single_test_features[0:1], single_test_labels[0:1]
            single_test_features = single_test_features.to(device)
            model.to(device)
            inference_times = []
            num_inferences = 100
            for _ in range(num_inferences):
                start_time = time.time()
                with torch.no_grad():
                    out_put = model(single_test_features)
                inference_times.append(time.time() - start_time)
            average_inference_time = sum(inference_times) / num_inferences
            print(f"Completed processing of {subfolder}. average time : {average_inference_time:.6f} s")
            log_file_path = os.path.join(latest_timestamp, 'inference_times_log.txt')
            with open(log_file_path, 'w') as log_file:
                log_file.write("average time : {average_inference_time:.6f} s")
            # print(f"")
    print(f"All complted")