'''
Rainbow DQN 网络架构
结合 Dueling DQN 和 Noisy Networks
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from DQN.NoisyLinear import NoisyLinear


class RainbowNet(nn.Module):
  """Rainbow DQN 网络，结合 Dueling 架构和 Noisy Networks"""

  def __init__(self, input_size, output_size, use_noisy=True):
    super(RainbowNet, self).__init__()
    self.use_noisy = use_noisy

    # 共享的卷积层（特征提取）
    self.conv1 = nn.Conv2d(input_size, 64, (2, 2))
    self.conv2 = nn.Conv2d(64, 128, (2, 2))
    self.conv3 = nn.Conv2d(128, 64, (2, 2))

    # 根据是否使用 Noisy Networks 选择层类型
    LinearLayer = NoisyLinear if use_noisy else nn.Linear

    # Dueling DQN: 分离价值流和优势流
    # 状态价值流 V(s)
    self.value_stream = nn.Sequential(
      LinearLayer(64, 128),
      nn.ReLU(),
      LinearLayer(128, 1)
    )

    # 动作优势流 A(s,a)
    self.advantage_stream = nn.Sequential(
      LinearLayer(64, 128),
      nn.ReLU(),
      LinearLayer(128, output_size)
    )

  def forward(self, x):
    # 输入x的维度为-1,16,4,4
    x = x.view(-1, 16, 4, 4).float()
    # 共享的卷积层
    x = F.relu(self.conv1(x))  # -1,64,3,3
    x = F.relu(self.conv2(x))  # -1,128,2,2
    x = F.relu(self.conv3(x))  # -1,64,1,1
    x = x.view(-1, 64)

    # 分别计算价值和优势
    value = self.value_stream(x)  # V(s)
    advantage = self.advantage_stream(x)  # A(s,a)

    # Dueling DQN 公式: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
    q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

    return q_values

  def reset_noise(self):
    """重置所有 NoisyLinear 层的噪声"""
    if not self.use_noisy:
      return

    for module in self.modules():
      if isinstance(module, NoisyLinear):
        module.reset_noise()
