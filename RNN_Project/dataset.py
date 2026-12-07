

from pathlib import Path

import numpy as np
import pandas as pd

# 项目根目录：本文件在 code/ 下，往上一层就是项目根
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sine.csv"


def load_series(path):
    """返回一维 float32 序列。"""
    df = pd.read_csv(path)
    return df["value"].to_numpy(dtype=np.float32)


def make_windows(series, window):
    """滑动窗口切训练样本：series[i:i+window] -> series[i+window]。"""
    xs, ys = [], []
    for i in range(len(series) - window):
        xs.append(series[i : i + window])
        ys.append(series[i + window])
    x = np.asarray(xs, dtype=np.float32)[..., None]   # (N, window, 1)
    y = np.asarray(ys, dtype=np.float32)[:, None]     # (N, 1)
    return x, y


def make_test_samples(series, n_train, window):
    """切测试样本：每个测试点都用它前面 window 个"真实值"做输入（一步预测）。"""
    xs, ys = [], []
    for t in range(n_train, len(series)):
        xs.append(series[t - window : t])
        ys.append(series[t])
    x = np.asarray(xs, dtype=np.float32)[..., None]   # (N, window, 1)
    y = np.asarray(ys, dtype=np.float32)[:, None]     # (N, 1)
    return x, y
