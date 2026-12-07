"""模型层：RNN 回归网络"""

import torch.nn as nn


class Rnn(nn.Module):
    """单层 RNN + 全连接输出头。"""

    def __init__(self, hidden=32):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)        # (B, window, hidden)
        return self.fc(out[:, -1])  # 取最后一个时间步做预测
