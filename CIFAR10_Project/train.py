import os

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import trainloader, testloader
from model import SimpleCNN

# ---------- 3. 训练 ----------
device = torch.device('cpu')
torch.set_num_threads(os.cpu_count() or 4)   # 用满 CPU 核心，加快训练
model = SimpleCNN().to(device)
print(f'使用设备: {device}')

criterion = nn.CrossEntropyLoss()                      # 交叉熵损失，常用于分类
optimizer = optim.Adam(model.parameters(), lr=0.001)   # Adam 优化器，不用调参，简单好用

num_epochs = 20
train_losses = []   # 记录每一轮的 loss（用于画 Loss 曲线）
train_accs = []     # 记录每一轮的准确率（用于画 Accuracy 曲线）

print('\n开始训练...')
print('Epoch |      Loss |  Accuracy')
print('------|----------|----------')
for epoch in range(num_epochs):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)                # 1 前向传播：模型给预测结果
        loss = criterion(outputs, labels)      # 2 算损失：预测和真实差多少
        optimizer.zero_grad()                  # 3 先清空上次的梯度
        loss.backward()                        # 4 反向传播：算出每步该往哪调
        optimizer.step()                       # 5 更新参数：真正"学习"一步

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total            # 本轮平均损失
    epoch_acc = correct / total                # 本轮训练准确率
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    print(f'{epoch+1:5d} | {epoch_loss:.6f} | {100*epoch_acc:.2f}%')


# ---------- 4. 测试 ----------
model.eval()
correct, total = 0, 0
with torch.no_grad():                       # 测试时不用算梯度，更快
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_acc = 100 * correct / total
print(f'\n===== 实验结果 =====')
print(f'测试集准确率: {test_acc:.2f}%')
print('模型已保存: simple_cnn_cifar10.pth')
torch.save(model.state_dict(), 'simple_cnn_cifar10.pth')

# 把每轮数据存成 txt
with open('result.txt', 'w', encoding='utf-8') as f:
    f.write('Epoch\tLoss\tAccuracy\n')
    for i in range(num_epochs):
        f.write(f'{i+1}\t{train_losses[i]:.6f}\t{100*train_accs[i]:.2f}%\n')
    f.write(f'Test_Accuracy\t\t{test_acc:.2f}%\n')
print('每轮数据已保存: result.txt')


# ---------- 5. 画 Loss 曲线 和 Accuracy 曲线 ----------
def draw_curves(losses, accs, test_acc, filename='training_curves.png'):
    """画两张子图并保存：左边 Loss 曲线，右边 Accuracy 曲线。"""
    import matplotlib
    matplotlib.use('Agg')                      # 无窗口环境也能保存图片
    import matplotlib.pyplot as plt
    # 让图片里的中文正常显示（否则中文标题会变成方框）
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    epochs = range(1, len(losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # 左图：Loss 曲线（应随训练不断下降）
    ax1.plot(epochs, losses, 'b-o', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('训练 Loss 曲线')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 右图：Accuracy 曲线（应随训练不断上升）
    ax2.plot(epochs, accs, 'r-o', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'训练 Accuracy 曲线 (测试集 {test_acc:.2f}%)')
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f'曲线图已保存: {filename}')

draw_curves(train_losses, train_accs, test_acc)