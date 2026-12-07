import csv
import os

import numpy as np
import matplotlib.pyplot as plt

# 解决中文显示
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 1. 载入数据集 =====================
# 数据集来自 compitition.rar：compitition/train.csv（训练集100行）、compitition/test.csv（测试集31行），两列 hours,score
def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [line for line in csv.reader(f) if line][1:]  # 跳过表头
    data = np.asarray(rows, dtype=float)
    return data[:, 0].reshape(-1, 1), data[:, 1].reshape(-1, 1)

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")
X_train, y_train = load_csv(os.path.join(data_dir, "train.csv"))
X_test, y_test = load_csv(os.path.join(data_dir, "test.csv"))

# ===================== 2. 手写梯度下降线性回归 =====================
class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, n_iter=1000):
        self.lr = learning_rate
        self.n_iter = n_iter
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros((n,1))
        self.b = 0.0
        for _ in range(self.n_iter):
            y_pred = X @ self.w + self.b
            # MSE损失
            loss = np.sum((y_pred - y)**2) / (2*m)
            self.loss_history.append(loss)
            # 梯度计算
            dw = (1/m) * X.T @ (y_pred - y)
            db = (1/m) * np.sum(y_pred - y)
            # 参数更新
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return X @ self.w + self.b

# ===================== 3. 多学习率对比实验 =====================
lr_list = [0.0001, 0.0005, 0.01]
models = {}

for lr in lr_list:
    model = LinearRegressionGD(learning_rate=lr, n_iter=1200)
    model.fit(X_train, y_train)  # 用训练集训练
    models[lr] = model
    # 用测试集评估
    y_test_pred = model.predict(X_test)
    mse = np.mean((y_test_pred - y_test) ** 2)
    ss_res = np.sum((y_test - y_test_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot
    print(f"学习率={lr:6.4f}  |  w={model.w[0][0]:.3f},  b={model.b:.3f}  |  测试集MSE={mse:.3f},  R²={r2:.3f}")

# ===================== 绘图1：不同学习率 Loss 下降曲线 =====================
plt.figure(figsize=(9,4.5))
for lr, model in models.items():
    plt.plot(model.loss_history, label=f"lr={lr}")
plt.xlabel("迭代次数")
plt.ylabel("Loss(均方误差)")
plt.title("不同学习率下损失随迭代变化")
plt.legend()
plt.grid(True)
plt.show()

# ===================== 绘图2：训练集拟合效果（选用合适学习率lr=0.01） =====================
best_model = models[0.01]
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

plt.figure(figsize=(8,4.5))
plt.scatter(X_train, y_train, c="dodgerblue", alpha=0.7, label="训练集数据")
plt.plot(X_train, y_train_pred, c='red', lw=2, label="梯度下降拟合直线")
plt.xlabel("hours（学习时长）")
plt.ylabel("score（成绩）")
plt.title("训练集拟合效果")
plt.legend()
plt.grid(True)
plt.show()

# ===================== 绘图3：测试集拟合效果 =====================
plt.figure(figsize=(8,4.5))
plt.scatter(X_test, y_test, marker="^", c="green", s=60, alpha=0.7, label="测试集真实值")
plt.plot(X_test, y_test_pred, 'rx', ms=10, label="测试集预测值")
plt.plot(X_train, y_train_pred, c='orange', lw=2, ls='--', label="训练集拟合直线（参考）")
plt.xlabel("hours（学习时长）")
plt.ylabel("score（成绩）")
plt.title("测试集拟合效果")
plt.legend()
plt.grid(True)
plt.show()
