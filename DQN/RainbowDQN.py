'''
Rainbow DQN 算法实现
结合以下技术：
1. Double DQN
2. Dueling DQN
3. Prioritized Experience Replay
4. Multi-step Learning
5. Noisy Networks
'''

import random
import time
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from collections import deque
from DQN.RainbowNet import RainbowNet
from DQN.ReplayMemory import ReplayMemory


class RainbowDQN(torch.nn.Module):
  def __init__(
      self,
      actions,
      input_size,
      output_size,
      memory_capacity=10000,
      lr=0.0001,
      path=None,
      device='cpu',
      n_step=3,  # Multi-step Learning 的步数
      use_noisy=True  # 是否使用 Noisy Networks
    ):
    super(RainbowDQN, self).__init__()
    self.start_time = time.time()
    self.trained_time = 0
    self.actions = actions
    self.n_step = n_step
    self.use_noisy = use_noisy

    # 使用 Rainbow 网络
    self.policy_net = RainbowNet(input_size, output_size, use_noisy=use_noisy)
    self.target_net = RainbowNet(input_size, output_size, use_noisy=use_noisy)
    self.target_net.load_state_dict(self.policy_net.state_dict())

    # 优先级经验回放
    self.memory = ReplayMemory(memory_capacity)

    # Multi-step buffer
    self.n_step_buffer = deque(maxlen=n_step)

    # 优化器
    self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
    self.criterion = nn.MSELoss()

    # 加载模型
    self.path = path
    if path is not None:
      self.load_model(path)
    else:
      self.path = "model_rainbow.pth"
      self.load_model()

    self.device = device

  def select_action(self, state):
    """选择动作（Noisy Networks 不需要 epsilon）"""
    # 重置噪声
    if self.use_noisy:
      self.policy_net.reset_noise()

    state = torch.tensor(state, dtype=torch.float).view(1, -1)
    with torch.no_grad():
      state = state.to(self.device)
      arr = self.policy_net(state)
      sorted_indices = torch.argsort(arr, descending=True)
      action = self.actions[sorted_indices[0][0].item()]
      return action

  def get_n_step_info(self):
    """计算 n-step 回报"""
    # 如果 buffer 未满，返回 None
    if len(self.n_step_buffer) < self.n_step:
      return None

    # 计算 n-step 回报
    reward = 0
    discount = 1.0
    for i, (_, _, _, r) in enumerate(self.n_step_buffer):
      reward += discount * r
      discount *= 0.99  # gamma

    # 返回 (s_0, a_0, s_n, r_n)
    state, action, _, _ = self.n_step_buffer[0]
    _, _, next_state, _ = self.n_step_buffer[-1]

    return (state, action, next_state, reward)

  def store_transition(self, state, action, next_state, reward):
    """存储转换，支持 multi-step learning"""
    # 添加到 n-step buffer
    self.n_step_buffer.append((state, action, next_state, reward))

    # 如果 buffer 满了，计算 n-step 回报并存储
    if len(self.n_step_buffer) == self.n_step:
      transition = self.get_n_step_info()
      if transition is not None:
        self.memory.push(transition)

  def update_priority(self, idxes, current_q_values, expected_q_values):
    """更新经验的优先级"""
    with torch.no_grad():
      td_errors = torch.abs(current_q_values - expected_q_values.unsqueeze(1))
      for i, td_error in enumerate(td_errors):
        self.memory.update_priority(idxes[i], td_error.item())

  def learn(self, batch_size, discount=0.99):
    """学习，使用 Double DQN + Multi-step"""
    if len(self.memory) < batch_size:
      return

    # 重置噪声
    if self.use_noisy:
      self.policy_net.reset_noise()
      self.target_net.reset_noise()

    # 从经验回放中采样
    idxes, weights = self.memory.sample(batch_size)
    transitions = [self.memory.memory[i] for i in idxes]

    batch_state, batch_action, batch_next_state, batch_reward = zip(*transitions)

    # 转换为索引
    batch_action = [self.actions.index(a) for a in batch_action]

    # 转换为张量
    batch_state = np.array(batch_state)
    batch_state = torch.tensor(batch_state, dtype=torch.float)
    batch_action = torch.tensor(batch_action, dtype=torch.long)
    batch_reward = torch.tensor(batch_reward, dtype=torch.float)
    batch_next_state = np.array(batch_next_state)
    batch_next_state = torch.tensor(batch_next_state, dtype=torch.float)

    # 移动到设备
    batch_state = batch_state.to(self.device)
    batch_action = batch_action.to(self.device)
    batch_reward = batch_reward.to(self.device)
    batch_next_state = batch_next_state.to(self.device)

    # 当前 Q 值
    batch_action = batch_action.unsqueeze(1)
    current_q_values = self.policy_net(batch_state).gather(1, batch_action)

    # Double DQN: 使用 policy_net 选择动作，使用 target_net 评估
    with torch.no_grad():
      # 使用 policy_net 选择最佳动作
      next_actions = self.policy_net(batch_next_state).argmax(1, keepdim=True)
      # 使用 target_net 评估该动作的 Q 值
      max_next_q_values = self.target_net(batch_next_state).gather(1, next_actions).squeeze(1)

    # Multi-step: discount factor 是 gamma^n
    n_step_discount = discount ** self.n_step
    expected_q_values = batch_reward + n_step_discount * max_next_q_values

    # 计算损失
    loss = self.criterion(current_q_values, expected_q_values.unsqueeze(1))

    # 优化
    self.optimizer.zero_grad()
    loss.backward()
    # 梯度裁剪
    torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
    self.optimizer.step()

    # 更新优先级
    self.update_priority(idxes, current_q_values, expected_q_values)

  def update(self):
    """更新目标网络"""
    self.target_net.load_state_dict(self.policy_net.state_dict())

  def save_model(self, filename='model_rainbow.pth'):
    """保存模型"""
    if self.path is None:
      self.path = filename
    torch.save({
      'state_dict': self.policy_net.state_dict(),
      'train_time': int(time.time() - self.start_time + self.trained_time),
    }, filename)

  def load_model(self, filename='model_rainbow.pth'):
    """加载模型"""
    if self.path is not None:
      filename = self.path
    if os.path.isfile(filename):
      model_params = torch.load(filename)
      self.policy_net.load_state_dict(model_params['state_dict'])
      self.target_net.load_state_dict(model_params['state_dict'])
      if 'train_time' in model_params:
        self.trained_time = model_params['train_time']

  def get_train_time(self):
    """获取训练时间"""
    if self.path is not None:
      filename = self.path
      if os.path.isfile(filename):
        model_params = torch.load(filename)
        if 'train_time' in model_params:
          return model_params['train_time']
    return 0
