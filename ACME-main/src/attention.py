import torch
import torch.nn as nn
import torch.nn.functional as F
# kernel_size=7
# 均值归一化函数
class VIFEM(nn.Module):
    def __init__(self, in_channels=3, reduction=16):
        super(VIFEM, self).__init__()

        # 通道注意力模块 (Channel Attention)
        self.channel_attention = ChannelAttention(in_channels, reduction)

        # 空间注意力模块 (Spatial Attention)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        # 先应用通道注意力
        x = self.channel_attention(x)

        # 然后应用空间注意力
        x = self.spatial_attention(x)

        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()

        # 通道注意力的结构
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 计算减少通道数的最小限制，避免为 0
        reduced_channels = max(in_channels // reduction, 1)  # 保证不会小于 1

        # 全连接层，用于生成通道权重
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        print("Input shape:", x.shape)  # 打印输入张量的形状，检查输入是否正常

        # 计算平均池化和最大池化
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        print("avg_out shape:", avg_out.shape)  # 打印 avg_out 的形状

        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        print("max_out shape:", max_out.shape)  # 打印 max_out 的形状

        # 将两种池化的结果加权融合
        out = avg_out + max_out
        attention_map = self.sigmoid(out)# 通过Sigmoid获得通道注意力权重

        # 返回三个值，原图、注意力图、以及加权后的特征
        return x, attention_map, x * attention_map

class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()

        # 空间注意力的卷积层
        self.conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算平均和最大池化结果
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 将两个通道合并起来
        x_cat = torch.cat([avg_out, max_out], dim=1)

        # 通过卷积层计算空间注意力
        return x * self.sigmoid(self.conv1(x_cat))
# # 测试 VIFEM 模块
# if __name__ == "__main__":
#     # 模拟一个RGB图像，大小为[batch_size, channels, height, width]
#     x = torch.randn(8, 3, 224, 224)  # 假设输入图像大小为224x224，3个通道（RGB）
#
#     model = VIFEM(in_channels=3)  # 输入是RGB图像
#     output = model(x)
#     print(output.shape)  # 输出形状，应该是[batch_size, channels, height, width]，channels会是sam和cam拼接后的结果