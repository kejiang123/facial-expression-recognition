# 基础数据处理库
import numpy as np
import pandas as pd
import os
import math
import pickle
import gc  # 内存管理：新增
import warnings
warnings.filterwarnings('ignore')  # 忽略无关警告

# 可视化库
import scikitplot
import seaborn as sns
from matplotlib import pyplot as plt
import matplotlib

# ========== Matplotlib配置 ==========
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']  # 中文支持
matplotlib.rcParams['axes.unicode_minus'] = False  # 负号显示
plt.rcParams['figure.dpi'] = 100  # 默认分辨率
plt.rcParams['savefig.dpi'] = 150  # 保存图片分辨率

# 机器学习工具
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight  # 类别权重：新增

# TensorFlow & Keras 3.x 核心导入
import tensorflow as tf
import keras
import keras_cv
from keras_cv import layers as cv_layers
from keras.optimizers import Adam, AdamW  # 新增AdamW优化器
import keras.optimizers as optimizers
from keras.models import Sequential
from keras.layers import Flatten, Dense, Conv2D, MaxPooling2D
from keras.layers import Dropout, BatchNormalization, LeakyReLU, Activation
from keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint  # 新增ModelCheckpoint
from keras.utils import to_categorical

# ========== 硬件加速配置（新增：提升训练速度） ==========
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    print(f"✅ 检测到GPU：{physical_devices[0]}，已启用内存动态增长")
else:
    print("⚠️ 未检测到GPU，使用CPU训练（速度较慢）")

# 遍历input目录下的所有文件
for dirname, _, filenames in os.walk('E:/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# ========== 数据增强（优化：固定seed保证可复现） ==========
data_augmentation = keras.Sequential([
    cv_layers.RandomFlip(mode="horizontal", seed=42),
    cv_layers.RandomRotation(factor=0.08, seed=42),  # 降低旋转幅度，避免表情失真
    cv_layers.RandomZoom(height_factor=0.08, width_factor=0.08, seed=42),
], name="data_augmentation")

# ========== 读取并预处理数据集 ==========
# 读取数据集
df = pd.read_csv('E:/kaggle/input/Facial Expression Recognitio/fer2026/fer2026/fer2013.csv')
print("数据集形状（行数, 列数）：", df.shape)
print("\n数据集前5行内容：")
print(df.head())

# 表情标签映射
emotion_labels = {0:'愤怒', 1:'厌恶', 2:'恐惧', 3:'快乐', 4:'悲伤', 5:'惊讶', 6:'中性'}
print("\n表情标签的唯一值：", df.emotion.unique())
print("标签含义：", emotion_labels)

# 统计各表情样本数量
emotion_counts = df.emotion.value_counts()
emotion_counts.name = "表情标签"
emotion_counts.index = emotion_counts.index.map(emotion_labels)
print("\n各表情标签的样本数量：")
print(emotion_counts)

# 绘制表情数量分布图
plt.figure(figsize=(12, 6))
ax = sns.countplot(x='emotion', data=df)
ticks = ax.get_xticks()
ax.set_xticks(ticks)
ax.set_xticklabels([emotion_labels[int(tick)] for tick in ticks], fontproperties='SimHei')
plt.title('面部表情识别数据集 - 各表情样本数量分布', fontsize=14, fontproperties='SimHei')
plt.xlabel('表情类别', fontsize=12, fontproperties='SimHei')
plt.ylabel('样本数量', fontsize=12, fontproperties='SimHei')

# 为每个柱子添加数值标签
for p in ax.patches:
    ax.annotate(f'{p.get_height():.0f}', 
               (p.get_x() + p.get_width() / 2., p.get_height()), 
               ha='center', va='center', 
               xytext=(0, 10), textcoords='offset points',
               fontsize=10, fontproperties='SimHei')

plt.tight_layout()
plt.savefig('表情样本分布.png', dpi=150)
plt.show()

# 计算图像尺寸
img_size = int(math.sqrt(len(df.pixels[0].split(' '))))
print(f"图像尺寸：{img_size}×{img_size}")

# 绘制表情示例图像
fig = plt.figure(1, (14, 14))
k = 1
for label in sorted(df.emotion.unique()):
    label_samples = df[df.emotion == label]
    sample_count = min(7, len(label_samples))
    for j in range(sample_count):
        px = label_samples.pixels.iloc[j]
        px = np.array(px.split(' ')).reshape(img_size, img_size).astype('float32')
        ax = plt.subplot(7, 7, k)
        ax.imshow(px, cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(emotion_labels[label], fontproperties='SimHei')
        k += 1

# 填充剩余子图
while k <= 49:
    ax = plt.subplot(7, 7, k)
    ax.axis('off')
    k += 1

plt.tight_layout()
plt.savefig('表情示例图.png', dpi=150)
plt.show()

# ========== 数据集筛选 ==========
INTERESTED_LABELS = [0, 2, 3, 4, 5, 6]  # 保留6类表情
df = df[df.emotion.isin(INTERESTED_LABELS)]
print(f"\n筛选后的数据集形状：{df.shape}")
filtered_label_codes = sorted(df.emotion.unique())
filtered_label_names = [emotion_labels[code] for code in filtered_label_codes]
print(f"筛选后保留的表情标签：{filtered_label_names}")

# ========== 图像数据转换 ==========
try:
    img_array = df.pixels.apply(lambda x: np.array(x.split(' ')).reshape(img_size, img_size, 1).astype('float32'))
    img_array = np.stack(img_array, axis=0)
    print(f"\n转换后的图像数组形状：{img_array.shape}")
except Exception as e:
    print(f"\n图像数组转换失败，错误信息：{str(e)}")

# ========== 标签编码 ==========
try:
    le = LabelEncoder()
    img_labels = le.fit_transform(df.emotion)
    img_labels = to_categorical(img_labels)
    print(f"\n转换后的标签数组形状：{img_labels.shape}")
    print(f"标签编码映射（原标签→编码后标签）：")
    for orig_code, encoded_code in zip(le.classes_, range(len(le.classes_))):
        print(f"  {orig_code}（{emotion_labels[orig_code]}） → {encoded_code}")
except Exception as e:
    print(f"\n标签编码转换失败，错误信息：{str(e)}")

# ========== 划分训练集/验证集 ==========
try:
    X_train, X_valid, y_train, y_valid = train_test_split(
        img_array, img_labels,
        shuffle=True, 
        stratify=img_labels,  # 分层划分，保证类别分布一致
        test_size=0.1, 
        random_state=42
    )
    print(f"\n数据集划分结果：")
    print(f"  训练集图像形状：{X_train.shape}")
    print(f"  验证集图像形状：{X_valid.shape}")
    print(f"  训练集标签形状：{y_train.shape}")
    print(f"  验证集标签形状：{y_valid.shape}")
except Exception as e:
    print(f"\n数据集划分失败，错误信息：{str(e)}")

# ========== 数据归一化 + 内存清理 ==========
X_train = X_train / 255.0  # 归一化到0-1区间
X_valid = X_valid / 255.0

# 清理无用变量，释放内存
del df, img_array, img_labels
gc.collect()

# ========== 计算类别权重（解决数据不平衡） ==========
y_train_int = np.argmax(y_train, axis=1)  # 转换为整数标签
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_int),
    y=y_train_int
)
class_weight_dict = dict(zip(np.unique(y_train_int), class_weights))
print(f"\n类别权重（解决数据不平衡）：")
for idx, weight in class_weight_dict.items():
    print(f"  {filtered_label_names[idx]}: {weight:.4f}")

# ========== 模型参数配置 ==========
img_width = X_train.shape[1]
img_height = X_train.shape[2]
img_depth = X_train.shape[3]
num_classes = y_train.shape[1]
print(f"\n模型输入参数：")
print(f"  图像宽度：{img_width}")
print(f"  图像高度：{img_height}")
print(f"  图像通道数：{img_depth}")
print(f"  分类类别数：{num_classes}")

# ========== 构建优化后的CNN模型 ==========
def build_net(optim):
    """构建深度卷积神经网络，增加权重衰减抗过拟合"""
    net = Sequential(name='Optimized_DCNN')
    
    # 输入层
    net.add(keras.Input(shape=(img_width, img_height, img_depth)))
    
    # 数据增强层（仅训练时生效）
    net.add(data_augmentation)
    
    # 卷积块1
    net.add(Conv2D(
        filters=64,
        kernel_size=(5,5),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),  # L2正则化
        name='conv2d_1'
    ))
    net.add(BatchNormalization(name='batchnorm_1'))
    net.add(Conv2D(
        filters=64,
        kernel_size=(5,5),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='conv2d_2'
    ))
    net.add(BatchNormalization(name='batchnorm_2'))
    net.add(MaxPooling2D(pool_size=(2,2), name='maxpool2d_1'))
    net.add(Dropout(0.3, name='dropout_1'))  # 降低dropout率，减少欠拟合

    # 卷积块2
    net.add(Conv2D(
        filters=128,
        kernel_size=(3,3),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='conv2d_3'
    ))
    net.add(BatchNormalization(name='batchnorm_3'))
    net.add(Conv2D(
        filters=128,
        kernel_size=(3,3),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='conv2d_4'
    ))
    net.add(BatchNormalization(name='batchnorm_4'))
    net.add(MaxPooling2D(pool_size=(2,2), name='maxpool2d_2'))
    net.add(Dropout(0.3, name='dropout_2'))

    # 卷积块3
    net.add(Conv2D(
        filters=256,
        kernel_size=(3,3),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='conv2d_5'
    ))
    net.add(BatchNormalization(name='batchnorm_5'))
    net.add(Conv2D(
        filters=256,
        kernel_size=(3,3),
        activation='elu',
        padding='same',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='conv2d_6'
    ))
    net.add(BatchNormalization(name='batchnorm_6'))
    net.add(MaxPooling2D(pool_size=(2,2), name='maxpool2d_3'))
    net.add(Dropout(0.4, name='dropout_3'))

    # 全连接层
    net.add(Flatten(name='flatten'))
    net.add(Dense(
        128,
        activation='elu',
        kernel_initializer='he_normal',
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name='dense_1'
    ))
    net.add(BatchNormalization(name='batchnorm_7'))
    net.add(Dropout(0.5, name='dropout_4'))

    # 输出层
    net.add(Dense(
        num_classes,
        activation='softmax',
        name='out_layer'
    ))
    
    # 编译模型
    net.compile(
        loss='categorical_crossentropy',
        optimizer=optim,
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    net.summary()
    return net

# =============================================================================
# ======================== 以下训练部分已完成，暂时注释 ========================
# 说明：模型已训练完成并保存，如需重新训练，移除以下注释即可
# =============================================================================
'''
# ========== 训练回调函数（优化：增加ModelCheckpoint） ==========
# 早停：防止过拟合，恢复最佳权重
early_stopping = EarlyStopping(
    monitor='val_accuracy',
    min_delta=0.0001,
    patience=15,  # 放宽patience，避免过早停止
    verbose=1,
    restore_best_weights=True,
    mode='max'
)

# 学习率调度：精度不提升时降低学习率
lr_scheduler = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.6,  # 学习率衰减因子
    patience=8,
    min_lr=1e-7,
    verbose=1,
    mode='max'
)

# 模型检查点：保存训练过程中的最佳模型
checkpoint = ModelCheckpoint(
    filepath='best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    save_weights_only=False,
    verbose=1,
    mode='max'
)

# 自定义回调：打印训练进度
class TrainingProgress(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 5 == 0:
            print(f"\n=== 第{epoch+1}轮训练总结 ===")
            print(f"训练准确率：{logs['accuracy']:.4f} | 验证准确率：{logs['val_accuracy']:.4f}")
            print(f"训练损失：{logs['loss']:.4f} | 验证损失：{logs['val_loss']:.4f}")

callbacks = [
    early_stopping,
    lr_scheduler,
    checkpoint,
    TrainingProgress()
]

# ========== 训练部分 ==========

# 优化器配置：AdamW（带权重衰减，优于Adam/Nadam）
optimizer = AdamW(
    learning_rate=0.0008,  # 降低学习率，更稳定
    weight_decay=1e-5,     # 权重衰减，抗过拟合
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-07
)

# 构建模型
model = build_net(optimizer)

# 训练参数
batch_size = 64  # 增大batch size，提升训练效率
epochs = 100

print("\n========== 开始模型训练 ==========")
print(f"训练轮数：{epochs} | 批次大小：{batch_size}")
print(f"训练集样本数：{len(X_train)} | 验证集样本数：{len(X_valid)}")

# 开始训练
history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    batch_size=batch_size,
    epochs=epochs,
    callbacks=callbacks,
    class_weight=class_weight_dict,  # 应用类别权重
    verbose=1,
    shuffle=True
)

# ========== 保存训练结果 ==========
# 保存训练历史
try:
    with open('training_history.pkl', 'wb') as f:
        pickle.dump({
            'history': history.history,
            'epoch': history.epoch,
            'params': history.params
        }, f)
    print("\n✅ 训练历史已保存为 training_history.pkl")
except Exception as e:
    print(f"\n❌ 保存训练历史失败：{str(e)}")

# 保存最终模型
try:
    model.save("model.h5")
    print("✅ 最终模型已保存为 model.h5")
    # 备份最佳模型
    if os.path.exists('best_model.h5'):
        import shutil
        shutil.copy2('best_model.h5', 'final_best_model.h5')
        print("✅ 最佳模型已备份为 final_best_model.h5")
except Exception as e:
    print(f"\n❌ 保存模型失败：{str(e)}")
'''
# =============================================================================
# ======================== 训练部分注释结束 ========================
# =============================================================================

# 清理内存
gc.collect()

# ========== 加载最佳模型 ==========
loaded_model = None
try:
    loaded_model = keras.models.load_model(
        'best_model.h5',
        custom_objects={
            'RandomFlip': cv_layers.RandomFlip,
            'RandomRotation': cv_layers.RandomRotation,
            'RandomZoom': cv_layers.RandomZoom
        }
    )
    print("\n✅ 已成功加载最佳模型")
    loaded_model.summary()
except Exception as e:
    print(f"\n❌ 模型加载失败：{str(e)}")

# ========== 训练过程可视化 ==========
# 读取训练历史
history_loaded = None
try:
    with open('training_history.pkl', 'rb') as f:
        full_history = pickle.load(f)
    
    class RestoredHistory:
        def __init__(self, history_dict, epoch_list):
            self.history = history_dict
            self.epoch = epoch_list
    
    history_loaded = RestoredHistory(full_history['history'], full_history['epoch'])
    print(f"\n✅ 成功读取训练历史，共{len(history_loaded.epoch)}轮")
except Exception as e:
    print(f"\n❌ 读取训练历史失败：{str(e)}")

# 绘制准确率/损失曲线
if history_loaded is not None:
    try:
        plt.figure(figsize=(14, 6))
        
        # 准确率曲线
        plt.subplot(1, 2, 1)
        plt.plot(history_loaded.epoch, history_loaded.history['accuracy'], label='训练集', linewidth=2)
        plt.plot(history_loaded.epoch, history_loaded.history['val_accuracy'], label='验证集', linewidth=2)
        plt.title('模型准确率变化曲线', fontsize=14, fontproperties='SimHei')
        plt.xlabel('训练轮次', fontsize=12, fontproperties='SimHei')
        plt.ylabel('准确率', fontsize=12, fontproperties='SimHei')
        plt.legend(prop={'family':'SimHei', 'size':10})
        plt.grid(True, alpha=0.3)
        
        # 损失曲线
        plt.subplot(1, 2, 2)
        plt.plot(history_loaded.epoch, history_loaded.history['loss'], label='训练集', linewidth=2)
        plt.plot(history_loaded.epoch, history_loaded.history['val_loss'], label='验证集', linewidth=2)
        plt.title('模型损失值变化曲线', fontsize=14, fontproperties='SimHei')
        plt.xlabel('训练轮次', fontsize=12, fontproperties='SimHei')
        plt.ylabel('损失值', fontsize=12, fontproperties='SimHei')
        plt.legend(prop={'family':'SimHei', 'size':10})
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('训练曲线.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ 训练曲线已保存为 训练曲线.png")
    except Exception as e:
        print(f"\n❌ 绘制训练曲线失败：{str(e)}")

# ========== 准确率/损失分布小提琴图 ==========
if history_loaded is not None:
    try:
        df_accu = pd.DataFrame({'训练集': history_loaded.history['accuracy'], '验证集': history_loaded.history['val_accuracy']})
        df_loss = pd.DataFrame({'训练集': history_loaded.history['loss'], '验证集': history_loaded.history['val_loss']})
        
        # 过滤异常值
        def remove_outliers(df_col):
            mean = df_col.mean()
            std = df_col.std()
            return df_col[(df_col > mean - 3*std) & (df_col < mean + 3*std)]
        
        df_accu['训练集'] = remove_outliers(df_accu['训练集'])
        df_accu['验证集'] = remove_outliers(df_accu['验证集'])
        df_loss['训练集'] = remove_outliers(df_loss['训练集'])
        df_loss['验证集'] = remove_outliers(df_loss['验证集'])
        
        # 绘制小提琴图
        fig = plt.figure(1, (14, 4))
        
        # 准确率小提琴图
        ax = plt.subplot(1, 2, 1)
        sns.violinplot(x="variable", y="value", data=pd.melt(df_accu))
        plt.title('准确率分布小提琴图', fontsize=14, fontproperties='SimHei')
        plt.xlabel('数据集类型', fontsize=12, fontproperties='SimHei')
        plt.ylabel('准确率', fontsize=12, fontproperties='SimHei')
        ticks_x = ax.get_xticks()
        ax.set_xticks(ticks_x)
        ax.set_xticklabels(ax.get_xticklabels(), fontproperties='SimHei', fontsize=10)
        
        # 损失值小提琴图
        ax = plt.subplot(1, 2, 2)
        sns.violinplot(x="variable", y="value", data=pd.melt(df_loss))
        plt.title('损失值分布小提琴图', fontsize=14, fontproperties='SimHei')
        plt.xlabel('数据集类型', fontsize=12, fontproperties='SimHei')
        plt.ylabel('损失值', fontsize=12, fontproperties='SimHei')
        ticks_x = ax.get_xticks()
        ax.set_xticks(ticks_x)
        ax.set_xticklabels(ax.get_xticklabels(), fontproperties='SimHei', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('性能分布小提琴图.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ 性能分布小提琴图已保存为 性能分布小提琴图.png")
    except Exception as e:
        print(f"\n❌ 绘制小提琴图失败：{str(e)}")

# ========== 混淆矩阵与分类报告 ==========
if loaded_model is not None and 'X_valid' in locals() and 'y_valid' in locals():
    try:
        # 模型预测
        yhat_probs = loaded_model.predict(X_valid, verbose=1)
        yhat_valid = np.argmax(yhat_probs, axis=1)
        y_true = np.argmax(y_valid, axis=1)
        
        # 混淆矩阵
        plt.figure(figsize=(10, 10))
        digit_labels = list(range(num_classes))
        chinese_labels = [emotion_labels[le.classes_[i]] for i in range(num_classes)]
        scikitplot.metrics.plot_confusion_matrix(
            y_true, yhat_valid,
            labels=digit_labels,
            normalize='true',
            title='模型混淆矩阵',
            cmap='Blues'
        )
        plt.xlabel('预测标签', fontproperties='SimHei', fontsize=12)
        plt.ylabel('真实标签', fontproperties='SimHei', fontsize=12)
        plt.xticks(digit_labels, chinese_labels, fontproperties='SimHei', fontsize=10)
        plt.yticks(digit_labels, chinese_labels, fontproperties='SimHei', fontsize=10)
        plt.tight_layout()
        plt.savefig('混淆矩阵.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ 混淆矩阵已保存为 混淆矩阵.png")
        
        # 统计错误率
        wrong_counts = np.sum(y_true != yhat_valid)
        total_counts = len(y_true)
        print(f'\n验证集总错误预测数：{wrong_counts}（总样本数：{total_counts}，错误率：{wrong_counts/total_counts:.4f}）\n')
        
        # 分类报告
        print("验证集分类报告：")
        print(classification_report(y_true, yhat_valid, target_names=chinese_labels))
    except Exception as e:
        print(f"\n❌ 生成混淆矩阵与分类报告失败：{str(e)}")

# ========== 愤怒恐惧悲伤样本预测可视化（修改核心部分） ==========
if loaded_model is not None and 'X_valid' in locals() and 'y_valid' in locals():
    try:
        # 标签映射（保持原有编码对应关系）
        mapper = {
            0: "愤怒",
            1: "恐惧",
            2: "快乐",
            3: "悲伤",
            4: "惊讶",
            5: "中性",
        }
        
        # 随机选择样本：愤怒(编码0)、恐惧(编码1)、悲伤(编码3)，各选9个
        np.random.seed(42)
        random_angry_imgs = np.random.choice(np.where(y_valid[:, 0]==1)[0], size=9)  # 愤怒样本
        random_fear_imgs = np.random.choice(np.where(y_valid[:, 1]==1)[0], size=9)   # 恐惧样本
        random_sad_imgs = np.random.choice(np.where(y_valid[:, 3]==1)[0], size=9)    # 悲伤样本
        
        # 绘制可视化图：3行9列（愤怒/恐惧/悲伤各一行）
        fig = plt.figure(1, (18, 10))
        for i in range(9):
            # 第一行：愤怒样本
            ax = plt.subplot(3, 9, i+1)
            sample_img = X_valid[random_angry_imgs[i],:,:,0]
            ax.imshow(sample_img, cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            pred_label = np.argmax(loaded_model.predict(sample_img.reshape(1,48,48,1), verbose=0), axis=1)[0]
            ax.set_title(f"真实：愤怒\n预测：{mapper[pred_label]}", fontsize=9, fontproperties='SimHei')
            
            # 第二行：恐惧样本
            ax = plt.subplot(3, 9, i+10)
            sample_img = X_valid[random_fear_imgs[i],:,:,0]
            ax.imshow(sample_img, cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            pred_label = np.argmax(loaded_model.predict(sample_img.reshape(1,48,48,1), verbose=0), axis=1)[0]
            ax.set_title(f"真实：恐惧\n预测：{mapper[pred_label]}", fontsize=9, fontproperties='SimHei')
            
            # 第三行：悲伤样本
            ax = plt.subplot(3, 9, i+19)
            sample_img = X_valid[random_sad_imgs[i],:,:,0]
            ax.imshow(sample_img, cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            pred_label = np.argmax(loaded_model.predict(sample_img.reshape(1,48,48,1), verbose=0), axis=1)[0]
            ax.set_title(f"真实：悲伤\n预测：{mapper[pred_label]}", fontsize=9, fontproperties='SimHei')
        
        plt.tight_layout()
        plt.savefig('愤怒恐惧悲伤样本预测.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✅ 愤怒恐惧悲伤样本预测图已保存为 愤怒恐惧悲伤样本预测.png")
    except Exception as e:
        print(f"\n❌ 绘制样本预测图失败：{str(e)}")

print("\n========== 训练流程全部完成 ==========")
print("生成的文件列表：")
print("- model.h5: 最终训练模型")
print("- best_model.h5: 训练过程中最佳模型")
print("- final_best_model.h5: 最佳模型备份")
print("- training_history.pkl: 训练历史数据")
print("- 表情样本分布.png: 数据集类别分布")
print("- 表情示例图.png: 各表情示例")
print("- 训练曲线.png: 准确率/损失变化曲线")
print("- 性能分布小提琴图.png: 性能分布可视化")
print("- 混淆矩阵.png: 模型混淆矩阵")
print("- 愤怒恐惧悲伤样本预测.png: 样本预测结果")