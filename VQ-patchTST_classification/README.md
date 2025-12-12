# VQ-PatchTST Classification Framework

基于预训练codebook的VQ-PatchTST时间序列分类任务框架。

## 📁 框架结构

```
VQ-patchTST_classification/
├── config.py                          # 配置管理文件
├── README.md                          # 说明文档
├── ETTh1/                             # ETTh1数据集实验
│   ├── run_etth1_96.py                # 预测长度96
│   └── run_etth1_336.py               # 预测长度336
├── ETTm1/                             # ETTm1数据集实验
│   ├── run_ettm1_96.py                # 预测长度96
│   └── run_ettm1_336.py               # 预测长度336
└── weather/                           # Weather数据集实验
    ├── run_weather_96.py              # 预测长度96
    └── run_weather_336.py             # 预测长度336
```

## 🚀 快速开始

### 1. 运行ETTh1数据集实验

```bash
# 预测长度96
cd VQ-patchTST_classification/ETTh1
python run_etth1_96.py

# 预测长度336
python run_etth1_336.py
```

### 2. 运行ETTm1数据集实验

```bash
# 预测长度96
cd VQ-patchTST_classification/ETTm1
python run_ettm1_96.py

# 预测长度336
python run_ettm1_336.py
```

### 3. 运行Weather数据集实验

```bash
# 预测长度96
cd VQ-patchTST_classification/weather
python run_weather_96.py

# 预测长度336
python run_weather_336.py
```

## 🏗️ 核心组件

### 1. 模型架构

- **`models/PatchTST_codebook.py`**: 基于预训练codebook的PatchTST分类模型
- **`layers/PatchTST_backbone_codebook.py`**: 支持VQ量化的PatchTST主干网络

### 2. 实验控制器

- **`exp/exp_code.py`**: 分类任务实验控制器，统一训练、验证、测试流程

### 3. 数据处理

- **`data_provider/data_factory_classification.py`**: 分类任务数据加载器
- 支持ETTh1、ETTm1、Weather数据集
- 自动将时间序列预测转换为分类任务

### 4. VQ量化

- **`codebook/`**: 存储预训练的VQ codebook文件
- 支持数据集专属codebook和通用codebook

## 🔧 配置参数

### 基础参数
```python
# 模型参数
model='PatchTST_Classifier'
d_model=128
n_heads=8
e_layers=3

# 序列参数
seq_len=336
pred_len=96/336
n_classes=12/15

# Patch参数
patch_len=16
stride=8
```

### VQ参数
```python
use_vq=True
vq_vocab_size=256
vq_embedding_dim=64
vq_commitment_cost=0.25
codebook_path='./codebook'
```

### 分类参数
```python
classification_method='quantile'  # 'quantile', 'uniform', 'kmeans'
classification_loss_weight=1.0
vq_loss_weight=0.1
```

## 📊 分类任务设计

### 分类标签生成

1. **输入序列**: `[batch_size, seq_len, features]`
2. **目标窗口**: `[pred_len]`的未来值
3. **分类方法**:
   - **Quantile**: 基于分位数离散化
   - **Uniform**: 均匀分布离散化
   - **K-means**: 基于聚类离散化

### 评估指标

- **Accuracy**: 分类准确率
- **Precision**: 加权精确率
- **Recall**: 加权召回率
- **F1-Score**: 加权F1分数

## 🎯 实验结果

运行实验后，结果将保存在 `./checkpoints/` 目录下：

```
checkpoints/
└── PatchTST_Classifier_ETTh1_96_quantile_vq256_lr0.0001/
    ├── checkpoint.pth                  # 最佳模型
    ├── logs/                          # 训练日志
    └── results.json                   # 测试结果
```

## 🛠️ 自定义实验

### 1. 修改分类数量

```bash
python run_etth1_96.py --n_classes 20
```

### 2. 调整模型参数

```bash
python run_etth1_96.py --d_model 256 --n_heads 16 --e_layers 4
```

### 3. 修改分类方法

```bash
python run_etth1_96.py --classification_method kmeans
```

### 4. 调整VQ参数

```bash
python run_etth1_96.py --vq_vocab_size 512 --vq_embedding_dim 128
```

### 5. 禁用VQ量化

```bash
python run_etth1_96.py --use_vq False
```

## 📈 性能优化建议

1. **Codebook选择**: 使用数据集专属codebook获得更好性能
2. **参数调整**:
   - 小数据集: 减少模型复杂度
   - 大数据集: 增加模型深度和宽度
3. **分类策略**:
   - 数值范围大时使用 'kmeans'
   - 均匀分布时使用 'uniform'
   - 一般情况使用 'quantile'

## 🐛 常见问题

### 1. CUDA out of memory
```bash
# 减少batch size
python run_etth1_96.py --batch_size 16
```

### 2. Codebook not found
```bash
# 确保codebook文件存在
ls codebook/
# 或使用通用codebook
python run_etth1_96.py --dataset_name generic
```

### 3. 数据集路径错误
```bash
# 指定正确路径
python run_etth1_96.py --root_path /path/to/dataset
```

## 📚 参考文献

1. **PatchTST**: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
2. **Vector Quantization**: Neural Discrete Representation Learning
3. **RevIN**: Reversible Instance Normalization for Time Series Forecasting

## 📝 更新日志

- **v1.0**: 初始版本，支持基础分类任务
- 支持3个数据集，2种预测长度
- 集成VQ量化和预训练codebook
- 完整的实验管理系统