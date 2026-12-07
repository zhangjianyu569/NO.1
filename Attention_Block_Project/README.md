# Attention_Block_Project

从零实现多头自注意力块（Embedding → Q/K/V → 缩放点积 → padding mask → softmax → 加权求和 → 残差+LayerNorm），
在 8 句小词表数据上逐阶段打印形状与注意力权重，用于理解 Attention 机制。

## 文件说明

- `main.py`：完整流程与逐阶段打印（词表数据已内置）
- `attention_vocab_dataset.py`：小词表与句子数据（原始附件）
- `requirements.txt`：仅依赖 PyTorch（CPU 不到 1 秒）
- `report.pdf`：方法、运行结果与分析
- `关于我对本次任务的一些思考，学习到的东西.md`：学习笔记

## 运行方法

```bash
pip install -r requirements.txt
python main.py
```

## 说明

模型为随机初始化、未训练（无 backward/optimizer），注意力权重接近均匀属预期；
本实验目的是验证机制与形状：每行权重和为 1、<PAD> 列恒为 0、输出向量融入全句信息。
