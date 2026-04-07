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
import lightgbm as lgb
from utu.config import *

labels = ['sand', 'wooden', 'carpet', 'grass', 'gravel']

def run_lightgbm_classification(data_path, log_dir,num_features):
    # 创建日志目录和设置logger
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(log_dir, current_time)
    os.makedirs(log_dir, exist_ok=True)
    # print(os.path.join(log_dir, 'run.log'))
    # logging.basicConfig(filename=os.path.join(log_dir, 'run.log'), level=logging.INFO)

    X_train_sub, y_train_sub, X_test, test_y = load_and_process_data(data_path, num_features)

    lgbm_model = lgb.LGBMClassifier()
    lgbm_model.fit(X_train_sub, y_train_sub)

    # 进行预测并生成报告
    y_pred = lgbm_model.predict(X_test)
    report = classification_report(test_y, y_pred, labels = [0, 1, 2, 3, 4], target_names = labels, digits=4)
    # 记录分类报告
    report_file_path = os.path.join(log_dir, 'log.txt')
    with open(report_file_path, "w") as file:
        file.write("Classification Report:\n" + report)
    # 生成并保存混淆矩阵
    plot_confusion_matrix(test_y, y_pred, labels, log_dir)

if __name__ == '__main__':
    # 使用函数
    data_path = '/home/bsrl/RL/WORMROBOT/TrainData/npy/WORM_all/npy'
    log_dir = '/home/bsrl/RL/WORMROBOT/log/lightGBM/all'
    subfolders = os.listdir(data_path)  # 获取所有子文件夹
    for step in n_steps_options:
        print(f"\n Processing  step {step} length...")
        dir_sub = os.path.join(data_path, f"window_{step}")
        subfolders = os.listdir(dir_sub)
        for subfolder in subfolders:
            subfolder_path = os.path.join(dir_sub, subfolder)
            log_dir_path = os.path.join(log_dir, f"window_{step}", subfolder)
            run_lightgbm_classification(subfolder_path, log_dir_path,40)
            print(f"Completed processing of {subfolder}.")
    print(f"Completed all")