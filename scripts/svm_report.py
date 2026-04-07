import torch
import torch.nn as nn
import numpy as np
from sklearn import svm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

train_x = torch.from_numpy(np.load(r'/TrainData/npy/WORM_all/X_train.npy')).float()
train_y = torch.from_numpy(np.load(r'/TrainData/npy/WORM_all/y_train.npy')).long()
test_x = torch.from_numpy(np.load(r'/TrainData/npy/WORM_all/X_test.npy')).float()
test_y = torch.from_numpy(np.load(r'/TrainData/npy/WORM_all/y_test.npy')).long()
val_x = torch.from_numpy(np.load(r'C:\Users\Hongsen Pang\PycharmProjects\pythonProject\Wormrobot\TrainData\npy\X_val.npy')).float()
val_y = torch.from_numpy(np.load(r'C:\Users\Hongsen Pang\PycharmProjects\pythonProject\Wormrobot\TrainData\npy\y_val.npy')).long()
# 假设train_x和test_x是已经加载好的numpy数组
# 只选取前40列特征进行训练


X_train = train_x[:, :, :40].reshape(train_x.shape[0], -1)  # 重新塑形为2D数组
X_test = test_x[:, :, :40].reshape(test_x.shape[0], -1)  # 同样的操作

# 转换标签为1D数组
y_train = train_y.numpy()
y_test = test_y.numpy()

# 初始化SVM模型
svm_model = svm.SVC(kernel='rbf')

# 训练模型
svm_model.fit(X_train, y_train)

# 在测试集上进行预测
y_pred = svm_model.predict(X_test)

# 生成并打印分类报告
print(classification_report(y_test, y_pred, digits=4))

# 生成混淆矩阵
cm = confusion_matrix(y_test, y_pred)

# 绘制混淆矩阵
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()