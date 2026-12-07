# LinearRegression_Project

不用任何机器学习库，纯 numpy 手写梯度下降线性回归：用学习时长(hours)预测成绩(score)，
并对比三个学习率(0.0001 / 0.0005 / 0.01)的收敛速度与测试集表现。

## 文件说明

- `3.2.py`：主脚本（手写 LinearRegressionGD 类：MSE 损失、梯度计算、参数更新；含三张绘图）
- `train.csv` / `test.csv`：配套数据（训练 100 行、测试 31 行，两列 hours,score）
- `requirements.txt`：仅 numpy + matplotlib

## 运行方法

```bash
pip install -r requirements.txt
python 3.2.py
```

脚本会弹出三张图窗口（Loss 对比、训练拟合、测试拟合）；无窗口环境可设 `MPLBACKEND=Agg` 只打印指标。

## 运行结果

运行后终端会打印三个学习率各自的 w、b 与测试集 MSE、R²。
