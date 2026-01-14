"""
快速测试脚本 - 验证所有改进是否正常工作
"""

import numpy as np
import torch
from env import env as environment
from DQN.DQN import DQN
from DQN.RainbowDQN import RainbowDQN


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


def test_env_fixes():
  """测试环境修复"""
  print("\n=== 测试 1: 环境修复 ===")
  env = environment(seed=42)

  # 测试 add_two 不会死循环（填满棋盘）
  print("测试 add_two 方法...")
  env.matrix = [[2**i for i in range(4)] for _ in range(4)]
  result = env.add_two(env.matrix)
  print("✓ add_two 在满棋盘时不会死循环")

  # 测试奖励函数
  print("测试增强的奖励函数...")
  env.reset()
  env.matrix = [[2, 4, 8, 16], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
  reward = env.getReward(score=4, isMerged=True)
  print(f"✓ 奖励函数返回: {reward:.2f}")
  assert reward != 0, "奖励函数应该有输出"

  print("环境修复测试通过!")


def test_improved_dqn():
  """测试改进的 DQN"""
  print("\n=== 测试 2: 改进的 DQN ===")
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  env = environment(seed=42)

  print("创建 DQN (带 epsilon-decay)...")
  dqn = DQN(
    actions=env.action_space,
    input_size=16,
    output_size=4,
    memory_capacity=1000,
    lr=0.0001,
    device=device,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.99
  ).to(device)

  # 测试 epsilon decay
  print(f"初始 epsilon: {dqn.get_epsilon()}")
  initial_epsilon = dqn.get_epsilon()
  dqn.decay_epsilon()
  print(f"衰减后 epsilon: {dqn.get_epsilon()}")
  assert dqn.get_epsilon() < initial_epsilon, "Epsilon 应该衰减"
  print("✓ Epsilon-decay 工作正常")

  # 测试选择动作
  print("测试动作选择...")
  env.reset()
  state = one_hot(env.state)
  action = dqn.select_action(state)
  print(f"✓ 选择的动作: {action}")
  assert action in env.action_space, "动作应该在动作空间内"

  # 测试学习
  print("测试学习过程...")
  for _ in range(50):  # 收集一些经验
    state = one_hot(env.state)
    action = dqn.select_action(state)
    new_state, reward, done, info = env.step(action)
    new_state = one_hot(new_state)
    dqn.memory.push((state, action, new_state, reward))
    if done:
      env.reset()

  dqn.learn(batch_size=16)
  print("✓ 学习过程无错误")

  print("改进的 DQN 测试通过!")


def test_rainbow_dqn():
  """测试 Rainbow DQN"""
  print("\n=== 测试 3: Rainbow DQN ===")
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  env = environment(seed=42)

  print("创建 Rainbow DQN...")
  rainbow = RainbowDQN(
    actions=env.action_space,
    input_size=16,
    output_size=4,
    memory_capacity=1000,
    lr=0.00025,
    device=device,
    n_step=3,
    use_noisy=True
  ).to(device)

  # 测试选择动作（无需 epsilon）
  print("测试 Noisy Networks 动作选择...")
  env.reset()
  state = one_hot(env.state)
  action = rainbow.select_action(state)
  print(f"✓ 选择的动作: {action}")
  assert action in env.action_space, "动作应该在动作空间内"

  # 测试 multi-step learning
  print("测试 Multi-step Learning...")
  for _ in range(10):
    state = one_hot(env.state)
    action = rainbow.select_action(state)
    new_state, reward, done, info = env.step(action)
    new_state = one_hot(new_state)
    rainbow.store_transition(state, action, new_state, reward)
    if done:
      env.reset()

  print(f"✓ N-step buffer 大小: {len(rainbow.n_step_buffer)}")
  assert len(rainbow.n_step_buffer) <= rainbow.n_step, "Buffer 大小应该 <= n_step"

  # 测试学习
  print("测试 Rainbow 学习...")
  for _ in range(50):
    state = one_hot(env.state)
    action = rainbow.select_action(state)
    new_state, reward, done, info = env.step(action)
    new_state = one_hot(new_state)
    rainbow.store_transition(state, action, new_state, reward)
    if done:
      env.reset()

  if len(rainbow.memory) >= 16:
    rainbow.learn(batch_size=16)
    print("✓ Rainbow 学习过程无错误")

  # 测试噪声重置
  print("测试 Noisy Networks 噪声重置...")
  rainbow.policy_net.reset_noise()
  print("✓ 噪声重置成功")

  print("Rainbow DQN 测试通过!")


def test_dueling_architecture():
  """测试 Dueling 架构"""
  print("\n=== 测试 4: Dueling DQN 架构 ===")
  from DQN.Net import Net
  from DQN.RainbowNet import RainbowNet

  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  print("测试 Dueling Net...")
  net = Net(input_size=16, output_size=4).to(device)
  dummy_input = torch.randn(1, 256).to(device)
  output = net(dummy_input)
  print(f"✓ Dueling Net 输出形状: {output.shape}")
  assert output.shape == (1, 4), "输出应该是 (batch, actions)"

  print("测试 Rainbow Net...")
  rainbow_net = RainbowNet(input_size=16, output_size=4, use_noisy=True).to(device)
  output = rainbow_net(dummy_input)
  print(f"✓ Rainbow Net 输出形状: {output.shape}")
  assert output.shape == (1, 4), "输出应该是 (batch, actions)"

  rainbow_net.reset_noise()
  print("✓ Noisy 层重置成功")

  print("Dueling 架构测试通过!")


def main():
  """运行所有测试"""
  print("=" * 60)
  print("开始测试所有改进...")
  print("=" * 60)

  try:
    test_env_fixes()
    test_improved_dqn()
    test_rainbow_dqn()
    test_dueling_architecture()

    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)
    print("\n所有改进已成功实现并验证!")
    print("\n下一步:")
    print("1. 运行 'python main2.py' 使用改进的 DQN")
    print("2. 运行 'python train_rainbow.py' 使用 Rainbow DQN")

  except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()


if __name__ == "__main__":
  main()
