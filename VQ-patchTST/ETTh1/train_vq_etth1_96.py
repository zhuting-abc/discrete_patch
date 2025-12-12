#!/usr/bin/env python3
"""
离散VQ-PatchTST Training Script for ETTh1 Dataset - Prediction Length 96
功能: ETTh1数据集的离散VQ-PatchTST训练，预测长度96
新增: 支持离散输出、双重VQ量化、智能词汇表构建
"""
import os
import sys
import torch
import numpy as np
import time
from datetime import datetime

# Add paths
sys.path.append('../../')
sys.path.append('../../exp')

from exp.exp_main import Exp_Main

def get_discrete_etth1_config(pred_len=96):
    """获取离散VQ-PatchTST的ETTh1配置"""
    args = type('Args', (), {
        # 基础模型配置
        'model': 'PatchTST',
        'model_id': f'DiscreteVQ_ETTh1_336_{pred_len}',
        'data': 'ETTh1',
        'root_path': '../../dataset/',
        'data_path': 'ETTh1.csv',
        'features': 'M',
        'seq_len': 336,
        'pred_len': pred_len,

        # 模型结构参数 - 适中的规模
        'e_layers': 3,
        'n_heads': 8,
        'd_model': 64,
        'd_ff': 128,
        'dropout': 0.1,
        'fc_dropout': 0.1,
        'head_dropout': 0.1,

        # PatchTST参数
        'patch_len': 16,
        'stride': 8,
        'padding_patch': 'end',
        'revin': 1,
        'affine': 0,
        'subtract_last': 0,
        'decomposition': 0,
        'kernel_size': 25,
        'individual': 0,
        'enc_in': 7,
        'c_out': 7,

        # 时间特征配置
        'freq': 'h',  # ETTh1是小时级数据
        'embed': 'timeF',
        'activation': 'gelu',
        'output_attention': False,
        'distil': True,
        'mix': True,

        # 🔥 离散输出核心配置
        'use_discrete_output': True,        # 启用离散输出
        'output_vocab_size': 128,           # 输出词汇表大小
        'discretization_method': 'quantile', # 离散化方法
        'output_codebook_dim': 64,          # 输出codebook维度
        'discrete_head_type': 'mixed',      # 预测头类型
        'classification_weight': 0.7,       # 分类损失权重
        'regression_weight': 0.3,           # 回归损失权重

        # 离散化RevIN配置
        'discretize_stats': False,          # 暂时关闭离散化统计量

        # 🔥 输入VQ配置 (保持原有)
        'use_vq': True,
        'num_bins': 64,
        'vocab_size': 500,
        'vq_weight': 0.1,
        'train_tokenizer': True,

        # 训练配置
        'num_workers': 4,
        'itr': 1,
        'train_epochs': 3,  # 充分训练轮数以训练VQ-tokenizer
        'patience': 10,
        'batch_size': 16,   # 适当减少批次大小以适应离散输出
        'learning_rate': 0.0001,
        'des': 'DiscreteVQ_ETTh1_96_test',
        'loss': 'MSE',
        'lradj': 'type1',
        'use_amp': False,
        'pct_start': 0.3,
        'is_training': 1,
        'checkpoints': './checkpoints/',
        'use_multi_gpu': False,
        'use_gpu': True,
        'gpu': 0,
        'use_gpu_print': True,
        'target': 'OT',
        'random_seed': 2021,
        'task': 'long_term_forest',
        'test_flop': False,

        # 🔥 PatchTST_backbone关键配置 - 确保创建head
        'head_type': 'flatten',  # 强制使用flatten head
        'pretrain_head': False,
        'individual': False,
    })()
    return args

def build_output_codebook(exp, args):
    """构建输出词汇表"""
    print("构建输出词汇表...")

    try:
        # 使用已存在的训练数据加载器
        if hasattr(exp, 'train_loader') and exp.train_loader:
            train_data_loader = exp.train_loader
        else:
            # 获取训练数据
            _, train_data_loader = exp._get_data(flag='train')

        # 收集训练数据用于构建词汇表
        all_targets = []
        print("   收集训练数据...")
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_data_loader):
            all_targets.append(batch_y.numpy())
            if i >= 200:  # 限制批次数，避免内存过大
                break

        if all_targets:
            train_data = np.concatenate(all_targets, axis=0)
            print(f"   收集到 {len(train_data)} 个样本用于构建词汇表")

            # 构建输出词汇表
            exp.model.build_output_codebook(train_data)
            print("输出词汇表构建完成")

            # 打印词汇表信息
            if hasattr(exp.model, 'output_codebook') and exp.model.output_codebook:
                print(f"   词汇表大小: {exp.model.output_codebook.vocab_size}")
                print(f"   离散化方法: {exp.model.output_codebook.discretization_method}")
                print(f"   已拟合: {exp.model.output_codebook.is_fitted}")
        else:
            print("未能收集到训练数据，将使用自适应解码")

    except Exception as e:
        print(f"构建输出词汇表时出错: {e}")
        print("   将使用自适应解码模式")

def run_discrete_inference_example(exp, args):
    """运行离散推理示例"""
    print("\n🔮 运行离散推理示例...")

    try:
        # 获取测试数据
        _, test_data_loader = exp._get_data(flag='test')

        # 获取一个批次的数据
        for batch_x, batch_y, batch_x_mark, batch_y_mark in test_data_loader:
            break

        print(f"输入数据形状: {batch_x.shape}")
        print(f"目标数据形状: {batch_y.shape}")

        # 设置为评估模式
        exp.model.eval()

        with torch.no_grad():
            # 确保数据在正确的设备上
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)

            # 离散推理
            model_output = exp.model(batch_x)

            # 处理模型输出
            if isinstance(model_output, tuple) and len(model_output) >= 2:
                output, vq_loss = model_output[0], model_output[1]
                discrete_info = model_output[2] if len(model_output) > 2 else None
            else:
                output = model_output
                vq_loss = torch.tensor(0.0, device=exp.device)
                discrete_info = None

            print(f"离散推理完成:")
            print(f"   连续输出形状: {output.shape}")
            print(f"   VQ损失: {vq_loss.item():.6f}")

            if discrete_info is not None:
                if isinstance(discrete_info, tuple):
                    class_logits, offset = discrete_info
                    print(f"   分类logits形状: {class_logits.shape}")
                    print(f"   连续偏移形状: {offset.shape}")

                    # 计算离散指标
                    if hasattr(exp.model, 'compute_discrete_metrics'):
                        discrete_metrics = exp.model.compute_discrete_metrics(class_logits, batch_y)
                        print(f"   离散指标:")
                        for metric, value in discrete_metrics.items():
                            if isinstance(value, torch.Tensor):
                                print(f"     {metric}: {value.item():.6f}")
                            else:
                                print(f"     {metric}: {value}")

                    # 计算离散损失
                    if hasattr(exp.model, 'compute_discrete_loss'):
                        losses = exp.model.compute_discrete_loss(discrete_info, batch_y)
                        print(f"   离散损失:")
                        for loss_name, loss_value in losses.items():
                            if isinstance(loss_value, torch.Tensor):
                                print(f"     {loss_name}: {loss_value.item():.6f}")
                else:
                    print(f"   离散输出形状: {discrete_info.shape}")

#             break

    except Exception as e:
        print(f"推理过程中出错: {e}")

def main():
    """主函数"""
    # 获取配置
    args = get_discrete_etth1_config(pred_len=96)

    print("=" * 80)
    print("离散VQ-PatchTST训练 - ETTh1数据集")
    print("=" * 80)
    print(f"数据集: ETTh1 (电力变压器小时级数据)")
    print(f"序列配置: seq_len={args.seq_len}, pred_len={args.pred_len}")
    print(f"模型配置: d_model={args.d_model}, n_heads={args.n_heads}, e_layers={args.e_layers}")
    print(f"模型ID: {args.model_id}")
    print(f"训练轮数: {args.train_epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"数据频率: {args.freq} (小时级)")

    print(f"\n离散输出配置:")
    print(f"  启用离散输出: {args.use_discrete_output}")
    print(f"  输出词汇表大小: {args.output_vocab_size}")
    print(f"  离散化方法: {args.discretization_method}")
    print(f"  预测头类型: {args.discrete_head_type}")
    print(f"  分类权重: {args.classification_weight}")
    print(f"  回归权重: {args.regression_weight}")
    print(f"  离散化统计量: {args.discretize_stats}")

    print(f"\nVQ配置:")
    print(f"  启用VQ: {args.use_vq}")
    print(f"  输入分箱数: {args.num_bins}")
    print(f"  BPE词汇表: {args.vocab_size}")
    print(f"  VQ损失权重: {args.vq_weight}")

    # 设置随机种子
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    # 设置GPU
    args.use_gpu = True if torch.cuda.is_available() else False
    device_str = f"GPU:{args.gpu}" if args.use_gpu else "CPU"
    print(f"\n使用设备: {device_str}")

    try:
        # 创建实验
        exp = Exp_Main(args)
        print("实验对象创建成功")

        # 打印模型配置
        if hasattr(exp.model, 'print_config'):
            exp.model.print_config()

        # 🔥 构建输出词汇表 (关键步骤)
        if args.use_discrete_output:
            build_output_codebook(exp, args)

        # 开始训练
        print(f"\n开始训练...")
        start_time = time.time()

        exp.train(setting=args.model_id)

        training_time = time.time() - start_time
        print(f"训练完成! 用时: {training_time:.2f}秒")
        print(f"   模型保存位置: {args.checkpoints}")

        # 测试模型
        print(f"\n开始评估...")
        test_results = exp.test(setting=args.model_id)

        if isinstance(test_results, dict):
            mse = test_results.get('mse', 0.0)
            mae = test_results.get('mae', 0.0)
        else:
            # 兼容旧版本返回格式
            mse, mae = test_results if isinstance(test_results, (list, tuple)) else (0.0, 0.0)

        # 计算RSE
        rse = np.sqrt(mse)

        print(f"最终结果:")
        print(f"   MSE: {mse:.6f}")
        print(f"   MAE: {mae:.6f}")
        print(f"   RSE: {rse:.6f}")

        # 🔥 运行离散推理示例
        if args.use_discrete_output:
            run_discrete_inference_example(exp, args)

        # 保存结果
        result_line = f"{args.model_id}\tmse:{mse:.6f}\tmae:{mae:.6f}\trse:{rse:.6f}\tdiscrete:{args.use_discrete_output}\ttrain_time:{training_time:.1f}s\n"

        with open('discrete_results.txt', 'a') as f:
            f.write(result_line)

        print(f"\n结果已保存到 discrete_results.txt")
        print(f"   结果: {result_line.strip()}")

        print(f"\n离散VQ-PatchTST实验完成!")

    except Exception as e:
        print(f"实验失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True

if __name__ == '__main__':
    main()