'''
激活函数使用ReLU
输入为一维数组表示的状态
输出为一维数组表示的动作的Q值
Dueling DQN 对偶网络
v网络计算出状态的价值 V(s)
a网络计算出每个动作的优势 A(s,a)
最终输出为 Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义 Dueling DQN 网络模型
class Net(nn.Module):
  def __init__(self, input_size, output_size):
    super(Net, self).__init__()
    # 共享的卷积层（特征提取）
    # 输入通道数为input_size,输出通道数为64,卷积核大小为2*2
    self.conv1 = nn.Conv2d(input_size, 64, (2, 2))
    self.conv2 = nn.Conv2d(64, 128, (2, 2))
    self.conv3 = nn.Conv2d(128, 64, (2, 2))

    # Dueling DQN: 分离价值流和优势流
    # 状态价值流 V(s) - 输出一个标量
    self.value_stream = nn.Sequential(
      nn.Linear(64, 128),
      nn.ReLU(),
      nn.Linear(128, 1)
    )

    # 动作优势流 A(s,a) - 输出每个动作的优势
    self.advantage_stream = nn.Sequential(
      nn.Linear(64, 128),
      nn.ReLU(),
      nn.Linear(128, output_size)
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
    value = self.value_stream(x)  # V(s): (batch_size, 1)
    advantage = self.advantage_stream(x)  # A(s,a): (batch_size, num_actions)

    # 使用 Dueling DQN 公式: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
    # 减去平均值使得优势函数的期望为0，提高稳定性
    q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

    return q_values