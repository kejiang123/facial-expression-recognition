# 基础数据处理库
import numpy as np
import pandas as pd
import os
import math
import pickle  # 新增：用于保存/读取训练历史数据

# 可视化库
import scikitplot
import seaborn as sns
from matplotlib import pyplot as plt  # 导入别名是plt，后续统一用plt
import matplotlib

# ========== 可选：开启Matplotlib交互模式，避免show()阻塞（适合批量运行） ==========
# plt.ion()  # 开启交互模式，plt.show()不会阻塞程序（注释掉则保持默认行为）

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']  # Windows系统
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 机器学习工具
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# TensorFlow & Keras 3.x 核心导入
import tensorflow as tf
import keras
import keras_cv
from keras_cv import layers as cv_layers
from keras.optimizers import Adam  # 保留原导入，同时新增optimizers别名导入
import keras.optimizers as optimizers  # 关键补充：导入优化器模块并命名为optimizers
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Flatten, Dense, Conv2D, MaxPooling2D
from keras.layers import Dropout, BatchNormalization, LeakyReLU, Activation
from keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from keras.utils import to_categorical

# 遍历input目录下的所有文件（Windows路径适配）
for dirname, _, filenames in os.walk('E:/kaggle/ceshi'):  # 修正路径为Windows格式
    for filename in filenames:
        print(os.path.join(dirname, filename))

# 定义KerasCV数据增强流水线（复用你的原有定义）
data_augmentation = keras.Sequential([
    cv_layers.RandomFlip(mode="horizontal"),
    cv_layers.RandomRotation(factor=0.1),
    cv_layers.RandomZoom(height_factor=0.1, width_factor=0.1),
], name="data_augmentation")

# 读取面部表情识别数据集
df = pd.read_csv('E:/kaggle/ceshi/input/emotions.csv')
# 打印数据集信息
print("数据集形状（行数, 列数）：", df.shape)
print("\n数据集前5行内容：")
print(df.head())

# 定义表情标签映射
emotion_labels = {0:'愤怒', 1:'厌恶', 2:'恐惧', 3:'快乐', 4:'悲伤', 5:'惊讶', 6:'中性'}
print("\n表情标签的唯一值：", df.emotion.unique())
print("标签含义：", emotion_labels)