使用 nuScenes 数据集：3D检测、轨迹预测与环境上下文建模  自动驾驶数据集-nuScenes数据集 的应用 基于 LSTM 的轨迹预测模型
@[toc]
以下文字及代码仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bfad9410d3ea465fb25fc54ad709d47c.png)



**数据集描述：
自动驾驶-nuScenes数据集，适合自动驾驶研究。由Motional发布，包含波士顿和新加坡场景，总计547.98GB。配备多种传感器，如6个高清摄像头、1个激光雷达、5个毫米波雷达，支持纯视觉3D目标检测。每个场景约20秒，涵盖多种驾驶环境，增强适用性。数据丰富，有关键帧、中间帧和地图信息，支持地理环境分析。**



---

## 📦 一、nuScenes 数据集概述

| 项目 | 内容 |
|------|------|
| 总大小 | 约 547.98 GB（v1.0 full） |
| 场景数量 | 140 个场景（每个约 20 秒） |
| 地理位置 | 波士顿、新加坡 |
| 传感器配置 | 6 个摄像头、1 个激光雷达、5 个毫米波雷达 |
| 帧率 | 2 Hz（关键帧） |
| 标注内容 | 3D边界框、物体类别、属性、速度、姿态、地图信息等 |
| 支持任务 | 3D目标检测、多目标跟踪、行为预测、SLAM、语义地图等 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/34fca363ffed4ec78a39a076079c3a6b.png)


## 🧰 二、环境配置
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3ddb380dd49b4a93af98c4b0d96aa5a9.png)

### 1. 安装依赖

```bash
# 安装 nuScenes SDK
pip install nuscenes-devkit

# 安装其他依赖
pip install numpy pandas matplotlib opencv-python torch
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da4bcc649d744549b66c92976c742c13.png)

### 2. 下载数据集

前往 [nuScenes官网](https://www.nuscenes.org/nuscenes#download) 下载以下文件：

- `v1.0-trainval_meta.tgz`
- `v1.0-trainval01_boston.tar.gz` 到 `v1.0-trainval14_boston.tar.gz`
- `v1.0-trainval15_singapore.tar.gz` 到 `v1.0-trainval28_singapore.tar.gz`
- 所有摄像头图像、点云、标注文件等

解压后目录结构如下：

```
nuscenes/
├── v1.0-trainval/
├── samples/
├── sweeps/
└── maps/
```

---

## 📁 三、加载数据集并可视化

### 1. 初始化 nuScenes 对象

```python
from nuscenes.nuscenes import NuScenes

# 加载 nuScenes 数据集
nusc = NuScenes(version='v1.0-trainval', dataroot='/path/to/nuscenes', verbose=True)
```

### 2. 查看场景信息

```python
nusc.list_scenes()
my_scene = nusc.scene[0]
print(my_scene)
```

### 3. 查看一个样本（关键帧）

```python
first_sample_token = my_scene['first_sample_token']
sample = nusc.get('sample', first_sample_token)
print(sample)
```

### 4. 获取激光雷达数据并可视化

```python
lidar_token = sample['data']['LIDAR_TOP']
nusc.render_sample_data(lidar_token)
```

### 5. 获取图像并叠加3D边界框

```python
camera_token = sample['data']['CAM_FRONT']
nusc.render_sample_data(camera_token, with_anns=True)
```

---

## 🎯 四、使用 nuScenes 进行 3D 目标检测

### 1. 获取标注框

```python
ann_tokens = sample['anns']
for ann_token in ann_tokens:
    ann = nusc.get('sample_annotation', ann_token)
    print(ann['category_name'], ann['translation'], ann['size'])
```

### 2. 可视化 3D 框在激光雷达点云上

```python
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

# 获取激光雷达数据
lidar_data = nusc.get('sample_data', lidar_token)
lidar_filepath = nusc.get_sample_data_path(lidar_token)
points = np.fromfile(lidar_filepath, dtype=np.float32).reshape(-1, 5)

# 获取标注框
boxes = nusc.get_boxes(lidar_token)

# 可视化点云和框
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.1)
for box in boxes:
    corners = box.corners()
    for i in range(4):
        ax.plot([corners[0, i], corners[0, (i+1)%4]], 
                [corners[1, i], corners[1, (i+1)%4]], 
                [corners[2, i], corners[2, (i+1)%4]], c='r')

plt.show()
```

---

## 🚗 五、轨迹预测（Motion Prediction）示例

基于历史轨迹，使用 **LSTM 或 Transformer** 来预测未来轨迹。以下是一个基于 **LSTM 的轨迹预测模型** 示例。

### 1. 准备训练数据（模拟）

```python
import numpy as np

def get_trajectory_data(nusc, scene_token, steps=10):
    scene = nusc.get('scene', scene_token)
    sample_token = scene['first_sample_token']
    trajectories = []

    while sample_token:
        sample = nusc.get('sample', sample_token)
        ann_tokens = sample['anns']
        for ann_token in ann_tokens:
            ann = nusc.get('sample_annotation', ann_token)
            if 'vehicle' in ann['category_name']:
                trajectories.append(ann['translation'][:2])  # x, y
        sample_token = sample['next']

    # 转换为时间序列
    X, y = [], []
    for i in range(len(trajectories) - steps - 1):
        X.append(trajectories[i:i+steps])
        y.append(trajectories[i+steps])
    return np.array(X), np.array(y)

X, y = get_trajectory_data(nusc, scene['token'], steps=10)
```

### 2. 构建 LSTM 模型

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential()
model.add(LSTM(64, input_shape=(X.shape[1], X.shape[2])))
model.add(Dense(2))
model.compile(optimizer='adam', loss='mse')
model.summary()
```

### 3. 训练模型

```python
model.fit(X, y, epochs=20, batch_size=32, validation_split=0.1)
```

### 4. 预测未来轨迹

```python
pred = model.predict(X[:1])
print("预测未来位置：", pred)
```

---

## 📈 六、Transformer 轨迹预测（进阶）

```python
from tensorflow.keras.layers import Input, Dense, LayerNormalization, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.layers import MultiHeadAttention, GlobalAveragePooling1D

def build_transformer_model(input_shape):
    inputs = Input(shape=input_shape)
    x = Dense(64)(inputs)

    attention_output = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = LayerNormalization(epsilon=1e-6)(x + attention_output)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.1)(x)
    x = LayerNormalization(epsilon=1e-6)(x + x)

    x = GlobalAveragePooling1D()(x)
    outputs = Dense(2)(x)
    return Model(inputs=inputs, outputs=outputs)

transformer_model = build_transformer_model((X.shape[1], X.shape[2]))
transformer_model.compile(optimizer='adam', loss='mse')
transformer_model.fit(X, y, epochs=20, batch_size=32)
```

---

## 🧠 七、结合环境上下文信息（进阶）

nuScenes 提供了丰富的上下文信息，包括：

- 道路图（`map`）
- 车道线（`lane`, `lane_connector`）
- 交通灯状态（`traffic_light`）
- 地图语义（`semantic_map`）

这些信息作为辅助输入，结合轨迹预测模型，提升预测精度。

### 示例：地图语义特征融合

```python
from nuscenes.map_expansion.map_api import NuScenesMap

# 加载地图
nusc_map = NuScenesMap(dataroot='/path/to/nuscenes', map_name='boston-seaport')

# 获取当前位置的地图信息
x, y, z = ann['translation']
map_patch = nusc_map.get_map_mask([x, y], patch_radius=50, layer_names=['drivable_area', 'ped_crossing'], canvas_size=(200, 200))
```

地图语义作为额外特征，拼接到轨迹输入中，或使用 CNN 提取地图特征后与轨迹特征融合。

---


