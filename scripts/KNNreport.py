import numpy as np
import logging
import os
import sys
sys.path.append('/home/bsrl/RL/WORMROBOT')
from datetime import datetime
from DataLoader.MLDataloader import *
from utu.utils import *
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from utu.config import *
import time

labels = ['sand', 'wooden', 'carpet', 'grass', 'gravel']

def run_knn_classification(data_path, log_dir, num_features, n_neighbors=5):
    # 创建日志目录和设置logger
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(log_dir, current_time)
    os.makedirs(log_dir, exist_ok=True)
    # print(os.path.join(log_dir, 'run.log'))
    # logging.basicConfig(filename=os.path.join(log_dir, 'run.log'), level=logging.INFO)

    X_train_sub, y_train_sub, X_test, test_y = load_and_process_data(data_path, num_features)
    print(X_train_sub.shape)
    # 初始化并训练KNN模型
    knn_model = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn_model.fit(X_train_sub, y_train_sub)

    # 进行预测并生成报告
    y_pred = knn_model.predict(X_test)
    report = classification_report(test_y, y_pred, labels = [0, 1, 2, 3, 4], target_names = labels, digits=4)
    # 记录分类报告
    report_file_path = os.path.join(log_dir, 'log.txt')
    total = 0
    with open(report_file_path, "w") as file:
        file.write("Classification Report:\n" + report)
        for _ in range(100):
            start_time = time.time()
            knn_model.predict(X_test[0].reshape(1,-1))
            end_time = time.time()
            duration_time = end_time - start_time
            total = total + duration_time
        avg = total / 100
        file.write("\nDuration time : {:.6f}".format(avg))
        print("\nDuration time : {:.6f}".format(avg))
    # 生成并保存混淆矩阵
    plot_confusion_matrix(test_y, y_pred, labels, log_dir)

if __name__ == '__main__':
    # 使用函数
    data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/npy'
    log_dir = '/home/bsrl/RL/WORMROBOT/log/knn/all'
    num_features=40
    for step in n_steps_options:
        print(f"\n Processing  step {step} length...")
        dir_sub = os.path.join(data_path, f"window_{step}")
        subfolders = os.listdir(dir_sub)
        for subfolder in subfolders:
            subfolder_path = os.path.join(dir_sub, subfolder)
            log_dir_path = os.path.join(log_dir, f"window_{step}", subfolder)
            run_knn_classification(subfolder_path, log_dir_path, num_features)
            print(f"Completed processing of {subfolder}.")
    print(f"Completed all")