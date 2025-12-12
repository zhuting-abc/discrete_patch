#!/usr/bin/env python3
"""
VQ-PatchTST 实验主文件 - 重新设计版本
完全适应新框架的统一数据接口和日志系统

特点：
1. 类型安全的指标处理
2. 统一的数据结构
3. 标准化的日志记录
4. VQ-VAE集成支持
5. 向后兼容性
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
from datetime import datetime
from typing import Dict, Any, Optional, Union, Tuple

# 导入数据相关模块
from data_provider.data_factory import data_provider

# 导入工具模块
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import RSE, CORR, MAE, MSE, RMSE, MAPE, MSPE

# 导入新的统一日志和数据结构
from utils.logger import create_logger
from utils.training_metrics import TrainingMetrics, MetricsAdapter

# 导入模型相关
from models.PatchTST import Model

class Exp_Main:
    """
    VQ-PatchTST 实验主类

    统一处理训练、验证和测试流程，集成新的日志系统和数据结构
    """

    def __init__(self, args):
        """
        初始化实验

        Args:
            args: 实验参数
        """
        self.args = args
        self.device = self._get_device()
        self.model = None
        self.train_loader = None
        self.vali_loader = None
        self.test_loader = None

        # 初始化日志系统
        experiment_name = getattr(args, 'model_id', 'experiment')
        self.logger = create_logger(experiment_name)

        # 记录配置
        self._log_configuration()

        # 先初始化模型（用于VQ训练器）
        self._build_model()
        # 再初始化数据（包括VQ训练器训练）
        self._prepare_data()

    def _get_device(self) -> torch.device:
        """获取计算设备"""
        if self.args.use_gpu and torch.cuda.is_available():
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Use GPU: {device}')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _log_configuration(self):
        """记录实验配置"""
        config = {
            'model': self.args.model,
            'data': self.args.data,
            'seq_len': self.args.seq_len,
            'pred_len': self.args.pred_len,
            'use_vq': self.args.use_vq,
            'num_bins': getattr(self.args, 'num_bins', 64),
            'vocab_size': getattr(self.args, 'vocab_size', 500),
            'batch_size': self.args.batch_size,
            'learning_rate': self.args.learning_rate,
            'train_epochs': self.args.train_epochs,
            'e_layers': self.args.e_layers,
            'n_heads': self.args.n_heads,
            'd_model': self.args.d_model,
            'd_ff': self.args.d_ff,
            'dropout': self.args.dropout,
            'activation': self.args.activation,
            'features': self.args.features,
            'target': self.args.target,
            'freq': self.args.freq,
            'embed': self.args.embed,
            'patch_len': self.args.patch_len,
            'stride': self.args.stride,
            'padding_patch': self.args.padding_patch,
            'revin': self.args.revin,
            'affine': self.args.affine,
            'subtract_last': self.args.subtract_last,
            'decomposition': self.args.decomposition,
            'kernel_size': self.args.kernel_size,
            'individual': self.args.individual,
            'enc_in': self.args.enc_in,
            'c_out': self.args.c_out,
            'vq_weight': getattr(self.args, 'vq_weight', 0.1),
            'random_seed': self.args.random_seed
        }
        self.logger.log_config(config)

    def _build_model(self):
        """构建模型"""
        try:
            self.model = Model(
                self.args,  # 传递args对象作为configs
                max_seq_len=max(self.args.seq_len, self.args.pred_len)
            ).float()

            # VQ配置将在模型内部处理

            self.model.to(self.device)

            # 多GPU支持
            if self.args.use_multi_gpu and torch.cuda.device_count() > 1:
                self.model = nn.DataParallel(self.model)

        except Exception as e:
            self.logger.log_error(e, "模型构建失败")
            raise

    def _prepare_data(self):
        """准备数据"""
        try:
            # 计算patch数量
            self.num_patches = int((self.args.seq_len - self.args.patch_len) / self.args.stride + 1)

            # 获取数据加载器
            self.train_set, self.train_loader = data_provider(self.args, 'train')
            self.vali_set, self.vali_loader = data_provider(self.args, 'val')
            self.test_set, self.test_loader = data_provider(self.args, 'test')

            # VQ-Tokenizer训练
            if hasattr(self.args, 'use_vq') and self.args.use_vq:
                self._train_vq_tokenizer()
                print("VQ-Tokenizer训练完成")
            else:
                print("VQ-Tokenizer训练未启用")

        except Exception as e:
            self.logger.log_error(e, "数据准备失败")
            raise

    def _get_data(self, flag: str = 'train'):
        """
        获取数据加载器 - 兼容现有推理代码

        Args:
            flag: 'train', 'val', or 'test'

        Returns:
            tuple: (dataset, dataloader)
        """
        try:
            if flag == 'train':
                return self.train_set, self.train_loader
            elif flag == 'val':
                return self.vali_set, self.vali_loader
            elif flag == 'test':
                return self.test_set, self.test_loader
            else:
                raise ValueError(f"Unknown flag: {flag}. Must be 'train', 'val', or 'test'")
        except Exception as e:
            self.logger.log_error(e, f"获取{flag}数据失败")
            raise

    def _train_vq_tokenizer(self):
        """训练VQ-Tokenizer"""
        try:
            print("=== Training VQ-Tokenizer ===")
            print("Training BPE tokenizer...")

            # 使用模型的fit_patch_generator方法训练BPE分词器
            self.model.fit_patch_generator(self.train_loader)

            print("BPE tokenizer training completed!")

            # 获取并显示patch信息
            patch_info = self.model.get_patch_info()
            print(f"Patch info: {patch_info}")

            # 记录到日志
            self.logger.log_message(f"VQ-Tokenizer training completed: {patch_info}")

        except Exception as e:
            self.logger.log_error(e, "VQ-Tokenizer训练失败")
            raise

    def _calculate_loss(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """计算损失"""
        # 确保预测和目标标签维度匹配
        # 如果目标标签比预测输出长，只使用最后pred_len个时间步
        if true.shape[1] > pred.shape[1]:
            target_y = true[:, -pred.shape[1]:, :]  # [batch_size, pred_len, features]
        else:
            target_y = true

        if self.args.loss == 'MSE':
            loss = nn.MSELoss()(pred, target_y)
        elif self.args.loss == 'MAE':
            loss = nn.L1Loss()(pred, target_y)
        else:
            loss = nn.MSELoss()(pred, target_y)
        return loss

    def _calculate_metrics(self, pred: torch.Tensor, true: torch.Tensor) -> Dict[str, float]:
        """
        计算评估指标

        Args:
            pred: 预测值
            true: 真实值

        Returns:
            Dict[str, float]: 指标字典
        """
        try:
            # 确保预测和目标标签维度匹配
            # 如果目标标签比预测输出长，只使用最后pred_len个时间步
            if torch.is_tensor(true) and torch.is_tensor(pred):
                if true.shape[1] > pred.shape[1]:
                    true = true[:, -pred.shape[1]:, :]  # [batch_size, pred_len, features]
                elif pred.shape[1] > true.shape[1]:
                    pred = pred[:, -true.shape[1]:, :]  # [batch_size, target_len, features]

            # 转换为numpy
            if torch.is_tensor(pred):
                pred = pred.detach().cpu().numpy()
            if torch.is_tensor(true):
                true = true.detach().cpu().numpy()

            # 计算指标
            mae = MAE(pred, true)
            mse = MSE(pred, true)
            rmse = RMSE(pred, true)
            mape = MAPE(pred, true)
            mspe = MSPE(pred, true)
            rse = RSE(pred, true)
            corr = CORR(pred, true)

            return {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'mspe': mspe,
                'rse': rse,
                'corr': corr
            }

        except Exception as e:
            self.logger.log_error(e, "指标计算失败")
            # 返回默认值
            return {
                'mae': float('inf'),
                'mse': float('inf'),
                'rmse': float('inf'),
                'mape': float('inf'),
                'mspe': float('inf'),
                'rse': float('inf'),
                'corr': float('inf')
            }

    def _extract_scalar_from_metrics(self, metrics: Union[float, np.ndarray, Dict]) -> float:
        """
        从指标中提取标量值

        Args:
            metrics: 指标数据（可能是标量、数组或字典）

        Returns:
            float: 标量损失值
        """
        if isinstance(metrics, dict):
            return float(metrics.get('loss', 0))
        elif isinstance(metrics, (int, float, np.floating)):
            return float(metrics)
        elif isinstance(metrics, np.ndarray):
            return float(metrics.item()) if metrics.size == 1 else float(np.mean(metrics))
        elif torch.is_tensor(metrics):
            return float(metrics.item())
        else:
            return 0.0

    def _create_training_metrics(self, loss_value: Union[float, np.ndarray, torch.Tensor],
                                predictions: Optional[torch.Tensor] = None,
                                targets: Optional[torch.Tensor] = None,
                                prefix: str = "train") -> TrainingMetrics:
        """
        创建训练指标对象

        Args:
            loss_value: 损失值
            predictions: 预测结果
            targets: 真实标签
            prefix: 前缀

        Returns:
            TrainingMetrics: 训练指标对象
        """
        # 提取标量损失
        loss_scalar = self._extract_scalar_from_metrics(loss_value)

        # 创建基础指标
        metrics = MetricsAdapter.create_training_metrics(
            loss=loss_scalar,
            predictions=predictions,
            targets=targets,
            use_vq=getattr(self.args, 'use_vq', False),
            epoch=0,
            model_id=getattr(self.args, 'model_id', ''),
            dataset=getattr(self.args, 'data', ''),
            frequency=getattr(self.args, 'freq', ''),
            prefix=prefix
        )

        return metrics

    def train(self, setting: str):
        """
        训练模型

        Args:
            setting: 实验设置名称
        """
        try:
            # 准备训练
            path = os.path.join(self.args.checkpoints, setting)
            if not os.path.exists(path):
                os.makedirs(path)

            time_now = time.time()

            train_steps = len(self.train_loader)
            early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

            # 优化器和学习率调度器
            model_optim = self._select_optimizer()
            scheduler = self._select_scheduler(model_optim)

            # 开始训练
            for epoch in range(self.args.train_epochs):
                epoch_start_time = time.time()

                # 记录epoch开始
                self.logger.log_epoch_start(epoch)

                # 训练一个epoch
                train_loss = self._train_epoch(model_optim, scheduler, epoch)

                # 验证和测试
                vali_metrics = self._validate()
                test_metrics = self._test()

                # 计算epoch时间
                epoch_time = time.time() - epoch_start_time

                # 创建训练指标对象
                train_metrics_obj = self._create_training_metrics(
                    train_loss, prefix="train"
                )

                # 计算VQ损失
                vq_loss = 0.0
                if getattr(self.args, 'use_vq', False):
                    # 确保train_loss是标量值
                    train_loss_scalar = self._extract_scalar_from_metrics(train_loss)
                    vq_loss = getattr(self.args, 'vq_weight', 0.1) * train_loss_scalar

                # 记录epoch结束
                self.logger.log_epoch_end(
                    epoch, train_metrics_obj, vali_metrics, test_metrics, vq_loss
                )

                # 打印训练信息
                train_loss_val = self._extract_scalar_from_metrics(train_loss)
                vali_loss_val = self._extract_scalar_from_metrics(vali_metrics) if vali_metrics else 0.0
                test_loss_val = self._extract_scalar_from_metrics(test_metrics) if test_metrics else 0.0

                print(f"Epoch: {epoch + 1} cost time: {epoch_time:.2f}s")
                print(f"Epoch: {epoch + 1}, Steps: {train_steps} | "
                      f"Train Loss: {train_loss_val:.7f} "
                      f"Vali Loss: {vali_loss_val:.7f} "
                      f"Test Loss: {test_loss_val:.7f}")

                # 早停检查
                early_stopping(vali_loss_val, self.model, path)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            # 加载最佳模型
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

            # 关闭日志
            self.logger.close()

            return self.model

        except Exception as e:
            self.logger.log_error(e, "训练过程失败")
            raise

    def _train_epoch(self, model_optim, scheduler, epoch) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        epoch_start_time = time.time()

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.train_loader):
            model_optim.zero_grad()

            # 数据移动到设备
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y_mark = batch_y_mark.float().to(self.device)

            # 前向传播 - PatchTST只需要输入数据
            model_output = self.model(batch_x)

            # 处理离散输出模式的返回值
            if isinstance(model_output, tuple) and len(model_output) == 3:
                outputs, vq_loss, _ = model_output  # 忽略离散输出信息
            else:
                outputs, vq_loss = model_output  # 标准返回值

            # 计算损失 - 数据维度已经匹配
            target_y = batch_y  # [batch_size, pred_len, features]

            pred_loss = self._calculate_loss(outputs, target_y)
            loss = pred_loss + 0.1 * vq_loss  # VQ损失权重

            # 反向传播
            loss.backward()
            model_optim.step()

            total_loss += loss.item()

            # 打印进度
            if (i + 1) % 100 == 0:
                speed = (time.time() - epoch_start_time) / (i + 1)
                left_time = speed * (len(self.train_loader) - i)
                print(f'\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}')
                print(f'\tspeed: {speed:.4f}s/iter; left time: {left_time:.2f}s')

        # 学习率调度
        if self.args.lradj == 'type1':
            adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
        elif scheduler is not None:
            scheduler.step()

        return total_loss / len(self.train_loader)

    def _validate(self) -> Optional[TrainingMetrics]:
        """验证模型"""
        try:
            self.model.eval()
            total_loss = 0.0
            all_predictions = []
            all_targets = []

            with torch.no_grad():
                for batch_x, batch_y, batch_x_mark, batch_y_mark in self.vali_loader:
                    # 数据移动到设备
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    # 前向传播 - PatchTST只需要输入数据
                    model_output = self.model(batch_x)
                    # 统一处理模型返回格式
                    if isinstance(model_output, tuple):
                        if len(model_output) >= 2:
                            outputs, vq_loss = model_output[0], model_output[1]
                        else:
                            outputs = model_output[0]
                            vq_loss = torch.tensor(0.0, device=self.device)
                    else:
                        outputs = model_output
                        vq_loss = torch.tensor(0.0, device=self.device)

                    # 计算损失
                    loss = self._calculate_loss(outputs, batch_y)
                    total_loss += loss.item()

                    # 收集预测和目标（维度已匹配）
                    all_predictions.append(outputs.cpu())
                    all_targets.append(batch_y.cpu())

            # 计算平均损失
            avg_loss = total_loss / len(self.vali_loader)

            # 计算详细指标
            if all_predictions and all_targets:
                pred_tensor = torch.cat(all_predictions, dim=0)
                target_tensor = torch.cat(all_targets, dim=0)
                return self._create_training_metrics(
                    avg_loss, pred_tensor, target_tensor, prefix="val"
                )

            return self._create_training_metrics(avg_loss, prefix="val")

        except Exception as e:
            self.logger.log_error(e, "验证过程失败")
            return None

    def _test(self) -> Optional[TrainingMetrics]:
        """测试模型"""
        try:
            self.model.eval()
            total_loss = 0.0
            all_predictions = []
            all_targets = []

            with torch.no_grad():
                for batch_x, batch_y, batch_x_mark, batch_y_mark in self.test_loader:
                    # 数据移动到设备
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    # 前向传播 - PatchTST只需要输入数据
                    model_output = self.model(batch_x)
                    # 统一处理模型返回格式
                    if isinstance(model_output, tuple):
                        if len(model_output) >= 2:
                            outputs, vq_loss = model_output[0], model_output[1]
                        else:
                            outputs = model_output[0]
                            vq_loss = torch.tensor(0.0, device=self.device)
                    else:
                        outputs = model_output
                        vq_loss = torch.tensor(0.0, device=self.device)

                    # 计算损失
                    loss = self._calculate_loss(outputs, batch_y)
                    total_loss += loss.item()

                    # 收集预测和目标（维度已匹配）
                    all_predictions.append(outputs.cpu())
                    all_targets.append(batch_y.cpu())

            # 计算平均损失
            avg_loss = total_loss / len(self.test_loader)

            # 计算详细指标
            if all_predictions and all_targets:
                pred_tensor = torch.cat(all_predictions, dim=0)
                target_tensor = torch.cat(all_targets, dim=0)
                return self._create_training_metrics(
                    avg_loss, pred_tensor, target_tensor, prefix="test"
                )

            return self._create_training_metrics(avg_loss, prefix="test")

        except Exception as e:
            self.logger.log_error(e, "测试过程失败")
            return None

    def _select_optimizer(self):
        """选择优化器"""
        model_optim = torch.optim.Adam(
            self.model.parameters(),
            lr=self.args.learning_rate
        )
        return model_optim

    def _select_scheduler(self, optimizer):
        """选择学习率调度器"""
        if self.args.lradj == 'type1':
            # 在每个epoch开始时调用adjust_learning_rate
            return None
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=1, gamma=0.98
            )
            return scheduler

    def test(self, setting: str) -> Tuple[float, float]:
        """
        测试模型

        Args:
            setting: 实验设置名称

        Returns:
            Tuple[float, float]: MSE和MAE
        """
        try:
            # 加载模型
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'

            if os.path.exists(best_model_path):
                self.model.load_state_dict(torch.load(best_model_path))
                print("加载模型成功: " + best_model_path)
            else:
                print("模型文件不存在，使用当前模型: " + best_model_path)

            # 测试
            test_metrics_obj = self._test()

            if test_metrics_obj is not None:
                mse = test_metrics_obj.standard_metrics.mse
                mae = test_metrics_obj.standard_metrics.mae

                print(f"测试完成 - MSE: {mse:.6f}, MAE: {mae:.6f}")

                # 记录最终分数
                self.logger.set_final_scores(test_metrics_obj)

                return mse, mae
            else:
                print("测试失败")
                return float('inf'), float('inf')

        except Exception as e:
            self.logger.log_error(e, "测试过程失败")
            print(f"测试失败: {e}")
            return float('inf'), float('inf')