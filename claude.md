# 2048 DQN 项目

## 项目概述

这是一个使用深度 Q 网络（Deep Q-Network, DQN）和 Rainbow DQN 训练 AI 智能体玩 2048 游戏的强化学习项目。项目基于 PyTorch 和 Gymnasium 框架实现，集成了多种 SOTA 强化学习技术。

## ✨ 最新更新

本项目已完成重大优化，实现了完整的 Rainbow DQN 算法：
- ✅ Epsilon-Decay 探索策略
- ✅ Dueling DQN 架构
- ✅ Noisy Networks
- ✅ Multi-step Learning
- ✅ Prioritized Experience Replay
- ✅ Double DQN
- ✅ 改进的奖励函数（启发式）

详见 [IMPROVEMENTS.md](IMPROVEMENTS.md) 获取完整更新说明。

## 项目结构

```
.
├── DQN/                      # DQN 算法实现
│   ├── DQN.py               # 改进的 DQN（带 Epsilon-Decay）
│   ├── Net.py               # Dueling DQN 网络
│   ├── RainbowDQN.py        # Rainbow DQN 完整实现 ⭐
│   ├── RainbowNet.py        # Rainbow 网络架构 ⭐
│   ├── NoisyLinear.py       # Noisy Networks 层 ⭐
│   └── ReplayMemory.py      # 优先级经验回放
├── constants/               # 常量定义
├── models/                  # 保存的模型文件
├── utils/                   # 工具类
│   ├── GameState.py         # 游戏状态管理
│   ├── KeyListener.py       # 键盘监听
│   ├── Matrix.py            # 矩阵操作
│   ├── Move.py              # 移动操作
│   └── TrainingLogger.py    # 训练日志
├── imgs/                    # 图片资源
├── env.py                   # 2048 游戏环境（含改进奖励函数）
├── main2.py                 # DQN 训练脚本（带 Epsilon-Decay）
├── train_rainbow.py         # Rainbow DQN 训练脚本 ⭐
├── verify.py                # 模型验证脚本
├── test_improvements.py     # 测试脚本 ⭐
├── model.pth                # 预训练模型权重
├── model2.pth               # 备用模型权重
├── requirements.txt         # 项目依赖
├── claude.md                # 项目文档
└── IMPROVEMENTS.md          # 改进说明文档 ⭐

⭐ = 新增文件
```

## 核心组件

### 环境（env.py）
- 实现了 Gymnasium 环境接口
- 4x4 游戏矩阵
- 动作空间：['w', 'd', 's', 'a']（上、右、下、左）
- 状态表示：扁平化的 16 维数组

### DQN 算法
- 使用神经网络近似 Q 函数
- 经验回放机制（Replay Memory）
- One-hot 编码状态表示（16 个通道，对应 2^0 到 2^15）

### 训练流程（main2.py）
- 采用 ε-greedy 策略进行探索
- 批量训练（batch_size=32）
- 防止陷入无效移动的机制（连续 10 步无效移动则终止）

## 依赖项

```txt
torch
gymnasium
numpy
tqdm
```

## 使用说明

### 方式一：使用改进的 DQN（推荐入门）
```bash
python main2.py
```
**特点**:
- Dueling DQN 架构
- Epsilon-decay 自适应探索
- 改进的启发式奖励函数
- 适合理解基础算法

### 方式二：使用 Rainbow DQN（推荐追求性能）
```bash
python train_rainbow.py
```
**特点**:
- 完整 Rainbow DQN 实现
- Noisy Networks 自适应探索
- Multi-step Learning (n=3)
- 更高的学习效率和稳定性

### 验证模型
```bash
python verify.py
```

### 测试改进
```bash
# 安装依赖
pip install -r requirements.txt

# 运行测试
python test_improvements.py
```

## 特点

1. **状态编码**：使用 one-hot 编码将游戏状态转换为 16×4×4 的张量
2. **奖励机制**：基于分数变化设计奖励函数
3. **无效移动处理**：连续无效移动会给予负奖励并终止回合
4. **模型保存**：训练过程中定期保存模型权重

## 算法对比

| 特性 | 原始 DQN | 改进 DQN | Rainbow DQN |
|------|----------|----------|-------------|
| 探索策略 | 固定 epsilon | Epsilon-decay | Noisy Networks |
| 网络架构 | 普通 CNN | Dueling CNN | Dueling CNN |
| 奖励函数 | 基础分数 | 启发式（4种） | 启发式（4种） |
| 经验回放 | 优先级 | 优先级 | 优先级 |
| 学习方式 | 单步 | 单步 | Multi-step (n=3) |
| 目标网络 | Double DQN | Double DQN | Double DQN |
| 训练效率 | 低 | 中 | 高 |
| 实现复杂度 | 中 | 中 | 高 |

## 改进的奖励函数

新的奖励函数结合了多种启发式策略：

1. **基础分数奖励**: 合并方块获得的分数
2. **空格奖励** (×0.5): 鼓励保持更多空格，提高灵活性
3. **单调性奖励** (×1.0): 鼓励数字按大小有序排列
4. **平滑度奖励** (×0.1): 鼓励相邻数字大小接近，便于合并
5. **角落奖励** (×5.0): 鼓励最大数字位于角落

这些启发式策略帮助 AI 学习更优的棋盘布局策略。

## 开发注意事项

- 环境状态空间较大，训练需要较长时间
- **DQN**: epsilon 从 1.0 自动衰减到 0.01，无需手动调整
- **Rainbow DQN**: 使用 Noisy Networks，无需 epsilon
- 模型文件较大（约 216KB），适合用于迁移学习
- 建议使用 GPU 加速训练过程
- 建议每 5-10 个训练周期更新目标网络
- 使用 `IMPROVEMENTS.md` 查看详细优化说明

## 已修复的问题

- ✅ 修复 `env.py` 中 `add_two` 方法的潜在无限循环
- ✅ 删除 `DQN.py` 中的死代码
- ✅ 实现探索率自适应衰减
- ✅ 完善奖励函数，引入启发式策略
- ✅ 实现完整的 Rainbow DQN 算法
