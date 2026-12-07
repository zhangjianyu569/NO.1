# CIFAR10_Project

用 PyTorch 在 CIFAR-10 数据集上训练一个简单卷积神经网络（SimpleCNN）做 10 类图像分类的入门实验。

## 文件说明

- `dataset.py`：数据加载与增强（随机水平翻转 + 标准化），首次运行自动下载 CIFAR-10 到 `./data`
- `model.py`：SimpleCNN 模型定义（3 个卷积池化块 + 2 层全连接）
- `train.py`：训练 20 轮（Adam, lr=0.001, batch=64, CPU），测试集评估，保存模型权重、每轮指标与曲线图

## 运行方法

```bash
pip install torch torchvision matplotlib
python train.py
```

## 运行产物

- `simple_cnn_cifar10.pth`：模型权重
- `result.txt`：每轮 Loss / Accuracy 与测试集准确率
- `training_curves.png`：Loss 与 Accuracy 曲线图

（`simple_cnn_cifar10.pth` 与 `result.txt` 在本机运行 `train.py` 后生成，未随仓库上传；训练曲线图已随报告提取上传。）

## 实验结果（20 epochs, CPU）

- 测试集准确率：**75.72%**；第 20 轮训练准确率：85.06%
- Loss：1.4957（第 1 轮）→ 0.4260（第 20 轮）

![训练曲线](training_curves.png)

## 文档

- `CIFAR10实验报告.pdf`：方法、结果与分析（含过拟合讨论与改进方向）
- `关于我对本次实验的一些思考和学习到的东西（CNN）.md`：学习笔记
- `requirements.txt`：环境依赖与安装说明
