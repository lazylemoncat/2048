'''
Noisy Networks for Exploration
在网络权重中添加参数化的噪声，实现自适应探索
替代传统的 epsilon-greedy 策略
'''

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
  """带噪声的线性层，用于 Rainbow DQN 的探索"""

  def __init__(self, in_features, out_features, std_init=0.5):
    super(NoisyLinear, self).__init__()
    self.in_features = in_features
    self.out_features = out_features
    self.std_init = std_init

    # 可学习的参数
    self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
    self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
    self.bias_mu = nn.Parameter(torch.empty(out_features))
    self.bias_sigma = nn.Parameter(torch.empty(out_features))

    # 噪声缓冲区（不是参数，不需要梯度）
    self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
    self.register_buffer('bias_epsilon', torch.empty(out_features))

    self.reset_parameters()
    self.reset_noise()

  def reset_parameters(self):
    """初始化参数"""
    mu_range = 1.0 / math.sqrt(self.in_features)
    self.weight_mu.data.uniform_(-mu_range, mu_range)
    self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
    self.bias_mu.data.uniform_(-mu_range, mu_range)
    self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

  def reset_noise(self):
    """重置噪声"""
    epsilon_in = self._scale_noise(self.in_features)
    epsilon_out = self._scale_noise(self.out_features)
    self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
    self.bias_epsilon.copy_(epsilon_out)

  def _scale_noise(self, size):
    """生成缩放噪声 (factorized Gaussian noise)"""
    x = torch.randn(size)
    return x.sign().mul_(x.abs().sqrt_())

  def forward(self, x):
    """前向传播，使用带噪声的权重"""
    if self.training:
      weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
      bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
    else:
      weight = self.weight_mu
      bias = self.bias_mu
    return F.linear(x, weight, bias)
