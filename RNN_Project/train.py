"""训练层：读取数据 → 训练 → 评估 → 画图。"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt

from dataset import BASE_DIR, DATA_PATH, load_series, make_windows, make_test_samples
from model import Rnn

# ------------------------------------------------------------------ 中文显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文字体
plt.rcParams["axes.unicode_minus"] = False              # 负号正常显示

# ------------------------------------------------------------------ 超参数
out_dir = BASE_DIR / "out"

window = 20        # 输入窗口长度
hidden = 32        # 隐藏层维度
batch_size = 32
epochs = 300
lr = 5e-3
train_ratio = 0.8  # 前 80% 训练，后 20% 测试
seed = 42


# ------------------------------------------------------------------ 训练
def main():
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读数据、按时间顺序划分
    series = load_series(DATA_PATH)
    n_train = int(len(series) * train_ratio)
    train_part, test_part = series[:n_train], series[n_train:]
    print(f"总点数 {len(series)}，训练 {len(train_part)}，测试 {len(test_part)}")

    # 2. 标准化：统计量只用训练段，避免信息泄漏
    mean, std = float(train_part.mean()), float(train_part.std())
    norm = lambda a: (a - mean) / std

    # 3. 训练样本
    x, y = make_windows(train_part, window)
    x, y = norm(x), norm(y)

    # 4. 测试样本（一步预测，输入用真实历史）
    x_test, y_test = make_test_samples(series, n_train, window)
    x_test, y_test = norm(x_test), norm(y_test)
    print(f"训练样本 {len(x)}，测试样本 {len(x_test)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    test_x, test_y = torch.from_numpy(x_test), torch.from_numpy(y_test)

    # 5. 建模 + 优化器
    model = Rnn(hidden)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 6. 训练
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防梯度爆炸
            optimizer.step()
            total += loss.item() * len(xb)
        losses.append(total / len(x))
        if epoch % 50 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss {losses[-1]:.6f}")

    # 7. 测试集预测（还原到原始量纲）
    model.eval()
    with torch.no_grad():
        pred = model(test_x).numpy().ravel() * std + mean
    true = y_test.ravel() * std + mean

    mse = float(np.mean((pred - true) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(pred - true)))
    r2 = float(1 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2))
    print(f"测试集  MSE={mse:.6f}  RMSE={rmse:.6f}  MAE={mae:.6f}  R2={r2:.4f}")

    # 8. 图 1：Loss 曲线
    fig1, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot(range(1, epochs + 1), losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Loss 下降曲线")
    ax.grid(alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(out_dir / "fig1_loss.png")
    print(f"已保存：{out_dir / 'fig1_loss.png'}")

    # 9. 图 2：真实 vs 预测
    test_idx = np.arange(n_train, len(series))
    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), dpi=120)

    ax1.plot(range(n_train), train_part, label="训练段（真实）", color="#4C72B0")
    ax1.plot(test_idx, test_part, label="测试段（真实）", color="#DD8452")
    ax1.plot(test_idx, pred, "--", label="预测", color="#C44E52")
    ax1.axvline(n_train - 0.5, color="gray", ls=":", lw=1)
    ax1.set_xlabel("时间步 t")
    ax1.set_ylabel("value")
    ax1.set_title("真实序列 vs 模型预测")
    ax1.grid(alpha=0.3)
    ax1.legend()

    k = min(40, len(test_idx))
    ax2.plot(test_idx[:k], true[:k], "o-", ms=3, label="真实")
    ax2.plot(test_idx[:k], pred[:k], "s--", ms=3, label="预测")
    ax2.set_xlabel("时间步 t")
    ax2.set_title(f"测试段前 {k} 个点放大")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig2.tight_layout()
    fig2.savefig(out_dir / "fig2_pred.png")
    print(f"已保存：{out_dir / 'fig2_pred.png'}")



    plt.show()


if __name__ == "__main__":
    main()

