#!/usr/bin/env python3
"""
VQ-PatchTST 
Python

"""

import os
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import numpy as np
import torch

#  ()
try:
    from .training_metrics import TrainingMetrics, MetricsAdapter
except ImportError:
    TrainingMetrics = None
    MetricsAdapter = None
    print("Warning: Could not import TrainingMetrics, using fallback implementation")

    # Fallback
    class TrainingMetrics:
        def __init__(self, loss=0.0, **kwargs):
            self.loss = loss
            self.vq_metrics = type('VQMetrics', (), {'vq_loss': 0.0})()
            self.standard_metrics = type('StandardMetrics', (), {'mse': 0.0, 'mae': 0.0})()
            self.classification_metrics = type('ClassificationMetrics', (), {'accuracy': 0.0})()
            self.loss_components = type('LossComponents', (), {})()
            self.metadata = type('TrainingMetadata', (), {})()
            self.custom_data = {}

        def is_classification(self):
            return self.classification_metrics.accuracy > 0

        def get_task_type(self):
            return "classification" if self.is_classification() else "regression"

    class MetricsAdapter:
        @staticmethod
        def adapt_legacy_metrics(metrics):
            if isinstance(metrics, dict):
                return TrainingMetrics(loss=metrics.get('loss', 0.0))
            else:
                return TrainingMetrics(loss=0.0)

        @staticmethod
        def create_training_metrics(loss, metadata=None):
            return TrainingMetrics(loss=loss, metadata=metadata or {})

# 
standard_logger = logging.getLogger(__name__)

class VQPatchTSTLogger:
    """
    VQ-PatchTST

    
    1. Python
    2. 
    3. 
    4. 
    5. VQ-PatchTST
    """

    def __init__(self, log_dir: str = "logs", experiment_name: str = "default"):
        """
        

        Args:
            log_dir: 
            experiment_name: 
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.start_time = datetime.now()

        # 
        self.experiment_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.experiment_dir, exist_ok=True)

        # 
        self.plots_dir = os.path.join(self.experiment_dir, "plots")
        self.checkpoints_dir = os.path.join(self.experiment_dir, "checkpoints")
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        # 
        self._setup_standard_logging()

        # 
        self.train_history = {
            "experiment_name": experiment_name,
            "start_time": self.start_time.isoformat(),
            "config": {},
            "metrics": {
                "train_loss": [],
                "val_loss": [],
                "test_loss": [],
                "train_mse": [],
                "val_mse": [],
                "test_mse": [],
                "train_mae": [],
                "val_mae": [],
                "test_mae": [],
                "train_rmse": [],
                "val_rmse": [],
                "test_rmse": [],
                "train_mape": [],
                "val_mape": [],
                "test_mape": [],
                "train_mspe": [],
                "val_mspe": [],
                "test_mspe": [],
                "train_rse": [],
                "val_rse": [],
                "test_rse": [],
                "vq_loss": [],
                "epoch_times": [],
                # 
                "train_accuracy": [],
                "val_accuracy": [],
                "test_accuracy": [],
                "train_precision": [],
                "val_precision": [],
                "test_precision": [],
                "train_recall": [],
                "val_recall": [],
                "test_recall": [],
                "train_f1_score": [],
                "val_f1_score": [],
                "test_f1_score": [],
                "vq_perplexity": [],
                "vq_usage_rate": [],
                "vq_balance_score": []
            },
            "best_scores": {},
            "final_scores": {}
        }

        # 
        self.log_file = os.path.join(self.experiment_dir, "training_log.json")
        self.csv_file = os.path.join(self.experiment_dir, "metrics.csv")
        self.config_file = os.path.join(self.experiment_dir, "config.json")

        # CSV
        self._init_csv()

        standard_logger.info(f"Logger initialized: {self.experiment_dir}")

    def _setup_standard_logging(self):
        """"""
        # 
        log_file_path = os.path.join(self.experiment_dir, "training.log")
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setLevel(logging.INFO)

        # 
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # 
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # logger
        standard_logger.handlers.clear()  # 
        standard_logger.addHandler(file_handler)
        standard_logger.addHandler(console_handler)
        standard_logger.setLevel(logging.INFO)

    def _init_csv(self):
        """CSV"""
        columns = [
            'epoch', 'train_loss', 'val_loss', 'test_loss',
            'train_mse', 'val_mse', 'test_mse',
            'train_mae', 'val_mae', 'test_mae',
            'train_rmse', 'val_rmse', 'test_rmse',
            'train_mape', 'val_mape', 'test_mape',
            'train_mspe', 'val_mspe', 'test_mspe',
            'train_rse', 'val_rse', 'test_rse',
            'vq_loss', 'epoch_time', 'timestamp',
            # 
            'train_accuracy', 'val_accuracy', 'test_accuracy',
            'train_precision', 'val_precision', 'test_precision',
            'train_recall', 'val_recall', 'test_recall',
            'train_f1_score', 'val_f1_score', 'test_f1_score',
            'vq_perplexity', 'vq_usage_rate', 'vq_balance_score'
        ]

        # DataFrameCSV
        pd.DataFrame(columns=columns).to_csv(self.csv_file, index=False)

    def log_config(self, config: Dict[str, Any]):
        """
        

        Args:
            config: 
        """
        self.train_history["config"] = config

        # JSON
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        standard_logger.info(f"Configuration saved: {self.config_file}")

    def log_epoch_metrics(self, epoch: int, train_metrics: Any,
                         val_metrics: Any = None, test_metrics: Any = None,
                         epoch_time: float = 0.0):
        """
        epoch

        Args:
            epoch: epoch
            train_metrics: TrainingMetrics
            val_metrics: 
            test_metrics: 
            epoch_time: epoch
        """
        try:
            # 
            train_metrics_obj = self._adapt_metrics(train_metrics, "train")
            val_metrics_obj = self._adapt_metrics(val_metrics, "val") if val_metrics is not None else None
            test_metrics_obj = self._adapt_metrics(test_metrics, "test") if test_metrics is not None else None

            # epoch
            train_metrics_obj.metadata.epoch = epoch
            if val_metrics_obj:
                val_metrics_obj.metadata.epoch = epoch
            if test_metrics_obj:
                test_metrics_obj.metadata.epoch = epoch

            # 
            standard_logger.info(f"Epoch {epoch} - Train: {train_metrics_obj}")
            if val_metrics_obj:
                standard_logger.info(f"Epoch {epoch} - Val: {val_metrics_obj}")
            if test_metrics_obj:
                standard_logger.info(f"Epoch {epoch} - Test: {test_metrics_obj}")

            # 
            self._update_legacy_history(train_metrics_obj, val_metrics_obj, test_metrics_obj, epoch_time)

            # CSV
            self._save_to_csv(epoch, train_metrics_obj, val_metrics_obj, test_metrics_obj, epoch_time)

            # 
            self._save_history()

        except Exception as e:
            standard_logger.error(f"Failed to log epoch metrics: {e}")

    def _adapt_metrics(self, metrics: Any, prefix: str) -> Optional[TrainingMetrics]:
        """
        

        Args:
            metrics: 
            prefix: train/val/test

        Returns:
            TrainingMetrics: 
        """
        if metrics is None:
            return None

        try:
            # TrainingMetrics
            if isinstance(metrics, TrainingMetrics):
                return metrics

            # 
            if isinstance(metrics, dict):
                return MetricsAdapter.adapt_legacy_metrics(metrics)

            # numpy float, torch tensor
            if isinstance(metrics, (int, float, np.floating, torch.Tensor)):
                if torch.is_tensor(metrics):
                    metrics = metrics.item()
                elif isinstance(metrics, np.floating):
                    metrics = float(metrics)

                return MetricsAdapter.create_training_metrics(
                    loss=metrics,
                    metadata={'prefix': prefix}
                )

            # 
            standard_logger.warning(f"Unknown metrics type: {type(metrics)}, trying to convert")
            return MetricsAdapter.adapt_legacy_metrics(metrics)

        except Exception as e:
            standard_logger.error(f"Failed to adapt metrics: {e}")
            # 
            return TrainingMetrics(loss=float('inf'))

    def _update_legacy_history(self, train_metrics: TrainingMetrics,
                              val_metrics: Optional[TrainingMetrics],
                              test_metrics: Optional[TrainingMetrics],
                              epoch_time: float):
        """"""
        # 
        self.train_history["metrics"]["train_loss"].append(train_metrics.loss)
        self.train_history["metrics"]["train_mse"].append(train_metrics.standard_metrics.mse)
        self.train_history["metrics"]["train_mae"].append(train_metrics.standard_metrics.mae)
        self.train_history["metrics"]["train_rmse"].append(train_metrics.standard_metrics.rmse)
        self.train_history["metrics"]["train_mape"].append(train_metrics.standard_metrics.mape)
        self.train_history["metrics"]["train_mspe"].append(train_metrics.standard_metrics.mspe)
        self.train_history["metrics"]["train_rse"].append(train_metrics.standard_metrics.rse)
        self.train_history["metrics"]["vq_loss"].append(train_metrics.vq_metrics.vq_loss)
        self.train_history["metrics"]["epoch_times"].append(epoch_time)

        # 
        if val_metrics:
            self.train_history["metrics"]["val_loss"].append(val_metrics.loss)
            self.train_history["metrics"]["val_mse"].append(val_metrics.standard_metrics.mse)
            self.train_history["metrics"]["val_mae"].append(val_metrics.standard_metrics.mae)
            self.train_history["metrics"]["val_rmse"].append(val_metrics.standard_metrics.rmse)
            self.train_history["metrics"]["val_mape"].append(val_metrics.standard_metrics.mape)
            self.train_history["metrics"]["val_mspe"].append(val_metrics.standard_metrics.mspe)
            self.train_history["metrics"]["val_rse"].append(val_metrics.standard_metrics.rse)

        # 
        if test_metrics:
            self.train_history["metrics"]["test_loss"].append(test_metrics.loss)
            self.train_history["metrics"]["test_mse"].append(test_metrics.standard_metrics.mse)
            self.train_history["metrics"]["test_mae"].append(test_metrics.standard_metrics.mae)
            self.train_history["metrics"]["test_rmse"].append(test_metrics.standard_metrics.rmse)
            self.train_history["metrics"]["test_mape"].append(test_metrics.standard_metrics.mape)
            self.train_history["metrics"]["test_mspe"].append(test_metrics.standard_metrics.mspe)
            self.train_history["metrics"]["test_rse"].append(test_metrics.standard_metrics.rse)

    def _save_to_csv(self, epoch: int, train_metrics: TrainingMetrics,
                    val_metrics: Optional[TrainingMetrics],
                    test_metrics: Optional[TrainingMetrics],
                    epoch_time: float):
        """CSV"""
        row = {
            'epoch': epoch,
            'train_loss': train_metrics.loss,
            'val_loss': val_metrics.loss if val_metrics else '',
            'test_loss': test_metrics.loss if test_metrics else '',
            'train_mse': train_metrics.standard_metrics.mse,
            'val_mse': val_metrics.standard_metrics.mse if val_metrics else '',
            'test_mse': test_metrics.standard_metrics.mse if test_metrics else '',
            'train_mae': train_metrics.standard_metrics.mae,
            'val_mae': val_metrics.standard_metrics.mae if val_metrics else '',
            'test_mae': test_metrics.standard_metrics.mae if test_metrics else '',
            'train_rmse': train_metrics.standard_metrics.rmse,
            'val_rmse': val_metrics.standard_metrics.rmse if val_metrics else '',
            'test_rmse': test_metrics.standard_metrics.rmse if test_metrics else '',
            'train_mape': train_metrics.standard_metrics.mape,
            'val_mape': val_metrics.standard_metrics.mape if val_metrics else '',
            'test_mape': test_metrics.standard_metrics.mape if test_metrics else '',
            'train_mspe': train_metrics.standard_metrics.mspe,
            'val_mspe': val_metrics.standard_metrics.mspe if val_metrics else '',
            'test_mspe': test_metrics.standard_metrics.mspe if test_metrics else '',
            'train_rse': train_metrics.standard_metrics.rse,
            'val_rse': val_metrics.standard_metrics.rse if val_metrics else '',
            'test_rse': test_metrics.standard_metrics.rse if test_metrics else '',
            'vq_loss': train_metrics.vq_metrics.vq_loss,
            'epoch_time': epoch_time,
            'timestamp': datetime.now().isoformat()
        }

        df = pd.DataFrame([row])
        df.to_csv(self.csv_file, mode='a', header=False, index=False)

    def _save_history(self):
        """JSON"""
        def convert_to_serializable(obj):
            """JSON"""
            if hasattr(obj, 'item'):  # numpy scalar or torch tensor
                return obj.item()
            elif hasattr(obj, 'tolist'):  # numpy array
                return obj.tolist()
            elif hasattr(obj, 'cpu'):  # torch tensor
                return obj.cpu().numpy().tolist()
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        try:
            # 
            serializable_history = convert_to_serializable(self.train_history)

            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            # 
            basic_history = {
                "experiment_name": self.train_history.get("experiment_name", "unknown"),
                "start_time": self.train_history.get("start_time", ""),
                "config": self.train_history.get("config", {}),
                "error": f"Failed to serialize full history: {str(e)}"
            }

            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(basic_history, f, indent=2, ensure_ascii=False)

    def log_message(self, message: str, level: str = "info"):
        """
        

        Args:
            message: 
            level: 
        """
        log_level = getattr(logging, level.upper(), logging.INFO)
        standard_logger.log(log_level, message)

    def log_error(self, error: Exception, context: str = ""):
        """
        

        Args:
            error: 
            context: 
        """
        error_msg = f"{context}: {str(error)}" if context else str(error)
        standard_logger.error(error_msg, exc_info=True)

    def update_best_scores(self, metrics: Any, metric_type: str = "val"):
        """
        

        Args:
            metrics: 
            metric_type:  (train/val/test)
        """
        try:
            # 
            metrics_obj = self._adapt_metrics(metrics, metric_type)
            if metrics_obj is None:
                standard_logger.warning(f"Cannot update best scores: metrics is None for {metric_type}")
                return

            # metrics_objTrainingMetrics
            if not isinstance(metrics_obj, TrainingMetrics):
                standard_logger.error(f"Expected TrainingMetrics, got {type(metrics_obj)}")
                return

            # 
            mse = metrics_obj.standard_metrics.mse
            mae = metrics_obj.standard_metrics.mae
            rmse = metrics_obj.standard_metrics.rmse
            mape = metrics_obj.standard_metrics.mape
            mspe = metrics_obj.standard_metrics.mspe
            rse = metrics_obj.standard_metrics.rse
            corr = metrics_obj.standard_metrics.corr

            # 
            current_best = self.train_history["best_scores"]

            if metric_type not in current_best:
                current_best[metric_type] = {}

            # 
            for metric_name, metric_value in [
                ("mse", mse), ("mae", mae), ("rmse", rmse),
                ("mape", mape), ("mspe", mspe), ("rse", rse), ("corr", corr)
            ]:
                if metric_value is not None:
                    best_key = f"{metric_type}_best_{metric_name}"
                    if best_key not in current_best or metric_value < current_best[best_key]:
                        current_best[best_key] = float(metric_value)
                        standard_logger.info(f"New best {metric_type} {metric_name}: {metric_value:.6f}")

        except Exception as e:
            standard_logger.error(f"Failed to update best scores: {e}")

    def set_final_scores(self, final_metrics: Any):
        """
        

        Args:
            final_metrics: 
        """
        try:
            metrics_obj = self._adapt_metrics(final_metrics, "final")
            if metrics_obj is None:
                return

            self.train_history["final_scores"] = {
                "mse": metrics_obj.standard_metrics.mse,
                "mae": metrics_obj.standard_metrics.mae,
                "rmse": metrics_obj.standard_metrics.rmse,
                "mape": metrics_obj.standard_metrics.mape,
                "mspe": metrics_obj.standard_metrics.mspe,
                "rse": metrics_obj.standard_metrics.rse,
                "corr": metrics_obj.standard_metrics.corr,
                "vq_loss": metrics_obj.vq_metrics.vq_loss,
                "timestamp": datetime.now().isoformat()
            }

            standard_logger.info(f"Final scores: {self.train_history['final_scores']}")

        except Exception as e:
            standard_logger.error(f"Failed to set final scores: {e}")

    def log_epoch_start(self, epoch: int):
        """
        epoch

        Args:
            epoch: epoch
        """
        standard_logger.info(f"=== Epoch {epoch} Started ===")

    def log_epoch_end(self, epoch: int, train_metrics: Any,
                     vali_metrics: Any = None, test_metrics: Any = None,
                     vq_loss: float = 0.0):
        """
        epoch

        Args:
            epoch: epoch
            train_metrics: 
            vali_metrics: 
            test_metrics: 
            vq_loss: VQ
        """
        try:
            # epoch
            epoch_time = 0.0  # epoch

            # 
            self.log_epoch_metrics(epoch, train_metrics, vali_metrics, test_metrics, epoch_time)

            #  - numpy
            if vali_metrics is not None:
                try:
                    self.update_best_scores(vali_metrics, "val")
                except Exception as e:
                    standard_logger.warning(f"Failed to update validation best scores: {e}")
            if test_metrics is not None:
                try:
                    self.update_best_scores(test_metrics, "test")
                except Exception as e:
                    standard_logger.warning(f"Failed to update test best scores: {e}")

            standard_logger.info(f"=== Epoch {epoch} Completed ===")

        except Exception as e:
            standard_logger.error(f"Failed to log epoch end: {e}")

    def close(self):
        """"""
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()

        standard_logger.info(f"Training completed. Duration: {duration:.2f}s")
        standard_logger.info(f"Log files saved in: {self.experiment_dir}")

        # 
        self._save_history()


def create_logger(experiment_name: str, log_dir: str = "logs") -> VQPatchTSTLogger:
    """
    

    Args:
        experiment_name: 
        log_dir: 

    Returns:
        VQPatchTSTLogger: 
    """
    return VQPatchTSTLogger(log_dir=log_dir, experiment_name=experiment_name)