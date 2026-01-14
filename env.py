import math
import random
from time import sleep
import gymnasium as gym
from utils.GameState import GameState
from utils.KeyListener import KeyListener
from utils.Matrix import Matrix
from utils.Move import Move
# from utils.Window import Window

class IllegalMove(Exception):
  pass

class env(gym.Env):
  def __init__(self, seed=None):
      random.seed(seed)
      # 初始化游戏状态
      self.gameState = GameState()
      # 动作集
      self.action_space = ['w', 'd', 's', 'a']
      # 初始化矩阵
      self.matrix = []
      # 游戏窗口
      self.window = None
      # 初始化游戏
      self.reset()
      # 游戏状态为将矩阵转化为一维数组
      self.state = self.flatten_matrix()
      # 分数
      self.score = 0
      # 游戏是否结束
      self.__done = False

  def add_two(self, matrix):
      # 先找出所有空位
      empty_cells = []
      for i in range(len(matrix)):
          for j in range(len(matrix[i])):
              if matrix[i][j] == 0:
                  empty_cells.append((i, j))

      # 如果没有空位，直接返回
      if not empty_cells:
          return matrix

      # 从空位中随机选择一个
      a, b = random.choice(empty_cells)
      matrix[a][b] = 2
      return matrix

  def reset(self):
    self.matrix = []
    for i in range(4):
      self.matrix.append([0] * 4)
    self.matrix = self.add_two(self.matrix)
    self.matrix = self.add_two(self.matrix)
    if self.window is not None:
      self.window.update_grid_cells(self.matrix)
    self.__done = False

  def flatten_matrix(self):
    arr = []
    for row in range(4):
      for col in range(4):
        if (self.matrix[row][col] == 0):
          arr.append(0)
        else:
          arr.append(self.matrix[row][col])
    return arr

  def get_matrix(self):
    arr = []
    for row in range(4):
      for col in range(4):
        arr.append(math.log2(self.matrix[row][col]))
    return arr

  def move(self, action):
      if action == "w":
          self.matrix, isMerged, score = Move.up(self.matrix)
      elif action == "s":
          self.matrix, isMerged, score = Move.down(self.matrix)
      elif action == "a":
          self.matrix, isMerged, score = Move.left(self.matrix)
      elif action == "d":
          self.matrix, isMerged, score = Move.right(self.matrix)
      if self.gameState.game_state(self.matrix) != 'not over':
          self.__done = True
      if isMerged and not self.__done:
          self.matrix = self.add_two(self.matrix)
      return score, isMerged

  def findMax(self, matrix):
      max_val = 0
      for i in range(16):
          if matrix[i] > max_val:
              max_val = matrix[i]
      return max_val

  def are_arrays_equal(self, arr1, arr2):
      # 检查维度是否相同
      if len(arr1) != len(arr2):
          return False
      for i in range(len(arr1)):
          if arr1[i] != arr2[i]:
              return False
      return True

  def count_empty_cells(self):
    """计算空格数量"""
    count = 0
    for row in self.matrix:
      for cell in row:
        if cell == 0:
          count += 1
    return count

  def get_monotonicity_score(self):
    """计算单调性得分（鼓励大数字排列在边角）"""
    totals = [0, 0, 0, 0]  # 上、下、左、右

    # 检查左右单调性
    for row in self.matrix:
      current = 0
      next_val = current + 1
      while next_val < 4:
        while next_val < 4 and row[next_val] == 0:
          next_val += 1
        if next_val >= 4:
          next_val -= 1
        current_value = math.log2(row[current]) if row[current] != 0 else 0
        next_value = math.log2(row[next_val]) if row[next_val] != 0 else 0
        if current_value > next_value:
          totals[0] += next_value - current_value
        elif next_value > current_value:
          totals[1] += current_value - next_value
        current = next_val
        next_val += 1

    # 检查上下单调性
    for col in range(4):
      current = 0
      next_val = current + 1
      while next_val < 4:
        while next_val < 4 and self.matrix[next_val][col] == 0:
          next_val += 1
        if next_val >= 4:
          next_val -= 1
        current_value = math.log2(self.matrix[current][col]) if self.matrix[current][col] != 0 else 0
        next_value = math.log2(self.matrix[next_val][col]) if self.matrix[next_val][col] != 0 else 0
        if current_value > next_value:
          totals[2] += next_value - current_value
        elif next_value > current_value:
          totals[3] += current_value - next_value
        current = next_val
        next_val += 1

    return max(totals[0], totals[1]) + max(totals[2], totals[3])

  def get_smoothness_score(self):
    """计算平滑度得分（相邻数字相似）"""
    smoothness = 0
    for i in range(4):
      for j in range(4):
        if self.matrix[i][j] != 0:
          value = math.log2(self.matrix[i][j])
          # 检查右边
          if j < 3 and self.matrix[i][j + 1] != 0:
            target_value = math.log2(self.matrix[i][j + 1])
            smoothness -= abs(value - target_value)
          # 检查下边
          if i < 3 and self.matrix[i + 1][j] != 0:
            target_value = math.log2(self.matrix[i + 1][j])
            smoothness -= abs(value - target_value)
    return smoothness

  def get_max_tile_in_corner(self):
    """检查最大数字是否在角落"""
    max_val = self.findMax(self.flatten_matrix())
    corners = [self.matrix[0][0], self.matrix[0][3], self.matrix[3][0], self.matrix[3][3]]
    return 1.0 if max_val in corners else 0.0

  def getReward(self, score, isMerged):
    """增强的奖励函数，结合多种启发式策略"""
    self.score += score
    reward = float(score)

    # 无效移动惩罚
    if not isMerged:
      reward = -10
      return reward

    # 基础分数奖励（主要奖励）
    reward = score

    # 空格奖励（鼓励保持空格）
    empty_cells = self.count_empty_cells()
    reward += empty_cells * 0.5

    # 单调性奖励
    monotonicity = self.get_monotonicity_score()
    reward += monotonicity * 1.0

    # 平滑度奖励
    smoothness = self.get_smoothness_score()
    reward += smoothness * 0.1

    # 最大数字在角落奖励
    corner_bonus = self.get_max_tile_in_corner()
    reward += corner_bonus * 5.0

    return reward

  def step(self, action):
      old_state = self.flatten_matrix()
      score, isMerged = self.move(action)
      self.state = self.flatten_matrix()
      reward = self.getReward(score, isMerged)
      info = {
          "score": score,
          "old_state": old_state,
          "action": action,
          "reward": reward,
          "isMerged": isMerged,
      }
      if self.window is not None:
          self.window.update_grid_cells(self.matrix)
      return self.state, reward, self.__done, info

  # 键盘事件
  def __key_down(self, event):
      self.matrix, done = KeyListener.key_down(event, self.matrix)
      if done:
          self.matrix = Matrix.add_two(self.matrix)
          self.window.update_grid_cells(self.matrix)
          grid_cells = self.window.getGridCells()
          self.gameState.showState(grid_cells, self.matrix)
      self.__done = done

  def render(self):
      # self.window = Window(self.__key_down)
      # 刷新格子文本组件
      # self.window.update_grid_cells(self.matrix)
      # self.window.mainloop()
      pass

  def close(self):
      pass
