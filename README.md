🎯 完整的VQ-PatchTST分类任务流程

  📁 入口脚本

  /share/users/rgzndrone/testzhuting/PatchTST_supervised/PatchTST_supervised/PatchTST_supervised/VQ-patchTST_classif
  ication
  - 主训练脚本，创建配置并启动训练流程
  - 导入 exp_code_final 中的 Exp_Code_Classifier_Final

  🏗️  实验控制器

  /share/users/rgzndrone/testzhuting/PatchTST_supervised/PatchTST_supervised/PatchTST_supervised/exp/exp_code_final.
  py
  - 核心实验控制类 Exp_Code_Classifier_Final
  - 负责模型构建、数据加载、训练循环、评估等

  🧠 模型相关文件

  1. /models/PatchTST_codebook.py
    - PatchTSTClassifier 类 - 主分类模型
    - VQCodebook 类 - 预训练codebook加载器
  2. /models/improved_vqvae.py
    - VQ-VAE相关模型定义

  🏗️  网络层架构

  1. /layers/PatchTST_backbone_codebook.py
    - 带codebook的PatchTST骨干网络
  2. /layers/PatchTST_backbone.py
    - PatchTST基础骨干网络
  3. /layers/PatchTST_layers.py
    - PatchTST专用层定义
  4. /layers/RevIN.py
    - 可逆实例归一化层
  5. /layers/Embed.py
    - 时间特征嵌入层
  6. /layers/Transformer_EncDec.py
    - Transformer编码器-解码器

  📊 数据处理相关

  1. /data_provider/data_factory_classification.py
    - Dataset_Classification 类 - 分类任务数据集
    - 数据预处理和标签生成
  2. /data_provider/data_factory_classification_fixed.py
    - 修复版分类数据加载器
  3. /data_provider/vqvae_data_loader.py
    - VQ-VAE训练用数据加载器

  🛠️  工具和辅助模块

  1. /utils/tools.py
    - 通用工具函数
  2. /utils/timefeatures.py
    - 时间特征提取
  3. /utils/metrics.py
    - 评估指标计算
  4. /utils/logger.py
    - 日志记录功能
