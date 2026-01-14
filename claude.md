# 2048 DQN 项目

## 项目概述

这是一个使用深度 Q 网络（Deep Q-Network, DQN）训练 AI 智能体玩 2048 游戏的强化学习项目。项目基于 PyTorch 和 Gymnasium 框架实现。

## 项目结构

```
.
├── DQN/                    # DQN 算法实现
│   ├── DQN.py             # DQN 主类
│   ├── Net.py             # 神经网络模型定义
│   └── ReplayMemory.py    # 经验回放缓冲区
├── constants/             # 常量定义
├── models/                # 保存的模型文件
├── utils/                 # 工具类
│   ├── GameState.py       # 游戏状态管理
│   ├── KeyListener.py     # 键盘监听
│   ├── Matrix.py          # 矩阵操作
│   ├── Move.py            # 移动操作
│   └── TrainingLogger.py  # 训练日志
├── imgs/                  # 图片资源
├── env.py                 # 2048 游戏环境（Gymnasium 接口）
├── main2.py               # 训练主程序
├── verify.py              # 模型验证脚本
├── model.pth              # 预训练模型权重
├── model2.pth             # 备用模型权重
└── requirements.txt       # 项目依赖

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

### 训练模型
```bash
python main2.py
```

### 验证模型
```bash
python verify.py
```

## 特点

1. **状态编码**：使用 one-hot 编码将游戏状态转换为 16×4×4 的张量
2. **奖励机制**：基于分数变化设计奖励函数
3. **无效移动处理**：连续无效移动会给予负奖励并终止回合
4. **模型保存**：训练过程中定期保存模型权重

## 开发注意事项

- 环境状态空间较大，训练需要较长时间
- 可以调整学习率、batch_size、epsilon 等超参数优化性能
- 模型文件较大（约 216KB），适合用于迁移学习
- 建议使用 GPU 加速训练过程
