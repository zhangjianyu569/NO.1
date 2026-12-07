# RNN_Project

单层 RNN 做正弦时间序列一步预测的入门实验：用前 20 个点预测第 21 个点。

## 文件说明

- `dataset.py` / `model.py` / `train.py`：数据窗口切分、RNN 模型、训练与评估（原代码在本地 code/ 子目录，上传时置于项目根）
- `data/sine.csv`：300 个时间步的正弦序列（含少量噪声）
- `requirements-RNN.txt`：环境依赖（实测 Python 3.10）
- `实验报告.pdf`：方法、结果与分析（窗口长度与隐藏维度的讨论）
- `关于我对本次实验的思考以及学习过程.md`：学习笔记
- `out/`：训练 Loss 曲线与真实vs预测对比图

## 运行方法

```bash
pip install -r requirements-RNN.txt
python train.py
```

## 实验结果（300 epochs, CPU）

- 测试集 MSE=0.004351，RMSE=0.065961，MAE=0.053717，**R2=0.9911**

![真实序列与预测对比](out/fig2_pred.png)
