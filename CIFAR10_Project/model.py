import torch.nn as nn


# ---------- 2. 构建简单的卷积神经网络 ----------
class SimpleCNN(nn.Module):
    """结构：3 层"卷积+池化"提取特征 + 2 层全连接做分类

    直观理解每一层在做什么：
    - 卷积层：像一个个"小放大镜"扫描图像，找边缘、颜色、形状等特征
    - 池化层：把图像缩小一半，留下最明显的特征，减少计算量
    - 全连接层：把提取到的特征综合起来，判断"像哪一类"
    """
    def __init__(self):
        super().__init__()
        # 每个卷积块 = 卷积 + 激活函数 + 池化
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  # (3,32,32) -> (16,32,32)
            nn.ReLU(),                                   # 激活函数，引入非线性
            nn.MaxPool2d(2),                             # 缩小一倍 -> (16,16,16)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # -> (32,16,16)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> (32,8,8)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # -> (64,8,8)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> (64,4,4)
        )
        # 全连接层：把 64*4*4=1024 个特征综合成 10 个类别的得分
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)   # 把特征图展平成一维向量
        x = self.fc(x)
        return x