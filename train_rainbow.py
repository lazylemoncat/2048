"""
Rainbow DQN 训练脚本
使用所有改进技术训练 2048 游戏智能体
"""

import os
import threading
import numpy as np
import torch
import tqdm
from env import env as environment
from DQN.RainbowDQN import RainbowDQN
from verify import verify
from utils.TrainingLogger import TrainingLogger


def one_hot(state):
  """将状态转换为 one-hot 编码"""
  state = np.array(state).reshape(4, 4)
  one_hot_state = np.zeros((16, state.shape[0], state.shape[1]), dtype=np.float32)
  basecode = np.eye(16)
  for m in range(state.shape[0]):
    for n in range(state.shape[1]):
      value = state[m, n]
      one_hot_state[:, m, n] = basecode[int(np.log2(value) if value != 0 else 0), :]
  return one_hot_state


def runModel(env, dqn, logger, batch_size=32, episodes=100, is_train=True):
  """运行模型进行训练或评估"""
  for _ in tqdm.trange(episodes):
    done = False
    env.reset()
    steps = 0
    invalid_steps = 0

    while not done:
      observation = env.state
      observation = one_hot(observation)
      action = dqn.select_action(observation)
      new_observation, reward, done, info = env.step(action)
      new_observation = one_hot(new_observation)

      # 跟踪无效移动
      if reward < 0:
        invalid_steps += 1
      else:
        invalid_steps = 0

      # 如果连续太多无效移动，提前结束
      if invalid_steps > 10:
        dqn.store_transition(observation, action, new_observation, -100)
        break

      # 存储转换（使用 multi-step）
      if is_train:
        dqn.store_transition(observation, action, new_observation, reward)

      observation = new_observation

      # 学习
      if len(dqn.memory) > batch_size and is_train:
        dqn.learn(batch_size)

      if done:
        break


def train(env, dqn):
  """训练循环"""
  i = 0
  logger = TrainingLogger()
  loggerIllegalMove = TrainingLogger()

  while True:
    print(f"第 {i} 次训练")
    i += 1

    # 训练
    runModel(env, dqn, logger)
    env.reset()

    # 验证
    average_num, highest_num, IllegalMove = verify(env, dqn, EPISODES=5)
    logger.log(highest_num)
    loggerIllegalMove.log(IllegalMove)

    # 定期保存和更新
    if i % 10 == 0:
      dqn.save_model(f"models/rainbow_model_{i}.pth")
      logger.plot()
      loggerIllegalMove.plot()
      logger.clear()
      loggerIllegalMove.clear()

    # 更新目标网络
    if i % 5 == 0:
      dqn.update()


def main():
  """主函数"""
  # 设置设备
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f"使用设备: {device}")

  # 创建环境
  env = environment(seed=1)

  # 创建 Rainbow DQN
  dqn = RainbowDQN(
    actions=env.action_space,
    input_size=16,
    output_size=4,
    memory_capacity=50000,  # 更大的经验池
    lr=0.00025,  # 学习率
    path=None,  # 从头开始训练，或指定模型路径
    device=device,
    n_step=3,  # 3-step learning
    use_noisy=True  # 使用 Noisy Networks
  ).to(device)

  print(f"训练时间: {dqn.get_train_time()} 秒")

  # 开始训练
  train(env, dqn)


if __name__ == "__main__":
  main()
