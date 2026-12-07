import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ---------- 1. 准备数据 ----------
# 数据增强：水平翻转
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),                      # 随机左右翻转
    transforms.ToTensor(),                                  # 图像像素(0~255) 转成张量(0~1)
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # 标准化，收敛更快更稳
])

# 下载并加载训练集、测试集（download=True 第一次会自动下载）
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')