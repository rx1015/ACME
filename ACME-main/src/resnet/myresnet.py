import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


# VIFEM 模块：通道注意力 + 空间注意力
class VIFEM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(VIFEM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        # 应用通道注意力
        x = self.channel_attention(x)
        # 应用空间注意力
        x = self.spatial_attention(x)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        return x * torch.sigmoid(out).unsqueeze(2).unsqueeze(3)


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.conv1(x_cat)
        return x * torch.sigmoid(attention_map)


# 自定义的 ResNet 模型
class myResnet(nn.Module):
    def __init__(self, resnet, if_fine_tune, device, se_reduction=16):
        """
        初始化自定义的ResNet模型。

        参数:
            resnet (nn.Module): 要包装的ResNet模型（如ResNet18、ResNet50等）
            if_fine_tune (bool): 是否允许微调（True为微调，False为冻结）
            device (torch.device): 设备（例如 'cuda' 或 'cpu'）
        """
        super(myResnet, self).__init__()
        self.resnet = resnet
        self.if_fine_tune = if_fine_tune
        self.device = device

        # VIFEM模块
        self.vifem = VIFEM(in_channels=2048, reduction_ratio=se_reduction)  # ResNet50的输出通道数是2048

        # 如果不进行微调，冻结所有层，除了最后的全连接层
        if not self.if_fine_tune:
            for param in self.resnet.parameters():
                param.requires_grad = False
            # 仅解冻最后的全连接层，以便进行训练
            for param in self.resnet.fc.parameters():
                param.requires_grad = True

    def forward(self, x, att_size=7):
        """
        自定义ResNet模型的前向传播。

        参数:
            x (torch.Tensor): 输入的图像张量
            att_size (int): 注意力特征的大小，默认是7x7

        返回:
            Tuple: 包含全局特征向量(x)、全连接层的特征(fc)和注意力特征(att)
        """
        # 通过ResNet的各层进行前向传播
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        fc = x.mean(3).mean(2)  # 全局特征向量: (B, C)

        # 获取注意力特征（从最后一层的空间特征）
        att = F.adaptive_avg_pool2d(x, [att_size, att_size])  # 注意力特征: (B, C, att_size, att_size)

        # 应用VIFEM（通道和空间注意力）
        x = self.vifem(x)

        # 最终的平均池化并将张量展平
        x = self.resnet.avgpool(x)
        x = x.view(x.size(0), -1)

        # 如果不进行微调，则将特征（x, fc, att）从计算图中分离出来
        if not self.if_fine_tune:
            x = Variable(x.data)
            fc = Variable(fc.data)
            att = Variable(att.data)

        return x, fc, att
