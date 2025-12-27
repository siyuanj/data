import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x) # 重新加权原始特征
    


# 1. 定义残差块 (Basic Block)
# 这是 ResNet 的基本细胞，包含两个卷积层和一个跳跃连接
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # SEBlock 
        self.se = SEBlock(out_channels)

        # Shortcut (捷径/跳跃连接) 处理
        # 如果输入输出维度不一致（比如stride=2导致图片变小，或者通道数改变），
        # 需要用 1x1 卷积调整 shortcut 的维度，才能相加
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        # 核心：将输入 x 直接加到输出上
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# 2. 定义主网络结构 (ResNet-18 Style)
class MyResNet(nn.Module):
    def __init__(self, num_classes=200):
        super(MyResNet, self).__init__()
        
        # 初始层：通常是一个较大的卷积核
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四个主要的残差层 (Layer 1-4)
        # 这里的数字 [2, 2, 2, 2] 表示每个 Layer 里面有 2 个 BasicBlock
        # 这是 ResNet-18 的标准配置
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        # 最后的分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # 全局平均池化

        # DropOut p=0.5 表示有 50% 的概率丢弃神经元
        self.dropout = nn.Dropout(p=0.5)


        self.fc = nn.Linear(512, num_classes)       # 全连接层映射到200类

        # 权重初始化
        self._initialize_weights()

    def _make_layer(self, out_channels, num_blocks, stride):
        layers = []
        # 每个Layer的第一个Block可能需要进行下采样(stride=2)
        layers.append(BasicBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        # 后面的Block不改变维度
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 前向传播流程
        x = F.relu(self.bn1(self.conv1(x))) # 初始卷积
        x = self.maxpool(x)                 # 下采样

        x = self.layer1(x)                  # Layer 1
        x = self.layer2(x)                  # Layer 2
        x = self.layer3(x)                  # Layer 3
        x = self.layer4(x)                  # Layer 4

        x = self.avgpool(x)                 # 全局池化
        x = torch.flatten(x, 1)             # 展平

        x = self.dropout(x)                 # Dropout


        x = self.fc(x)                      # 分类输出
        return x

# --- 测试代码 ---
if __name__ == '__main__':
    # 测试一下网络能不能跑通
    net = MyResNet(num_classes=200)
    print("模型定义成功！")
    
    # 创建一个模拟的输入数据 (BatchSize=2, RGB=3, Size=224x224)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = net(dummy_input)
    
    print(f"输入尺寸: {dummy_input.shape}")
    print(f"输出尺寸: {output.shape}") # 应该输出 (2, 200)