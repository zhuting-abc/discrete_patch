#!/usr/bin/env python3
"""
Fixed Experiment Controller for VQ-PatchTST Classification
修复版实验控制器，解决分类标签和训练问题
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, mean_absolute_error
import time
import csv
from datetime import datetime


class Exp_Code_Classifier_Final_Fixed:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if args.use_gpu and torch.cuda.is_available() else 'cpu')
        self.model = None
        self.train_loader = None
        self.test_loader = None
        self.criterion = None
        self.optimizer = None

        # Create directories for logging
        self.log_dir = getattr(args, 'log_dir', './logs/')
        self.checkpoints_dir = getattr(args, 'checkpoints', './checkpoints/')
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        print(f"[OK] Experiment initialized on device: {self.device}")

    def _build_model(self):
        """Build the VQ-PatchTST model"""
        try:
            from models.PatchTST_codebook import PatchTSTClassifier

            self.model = PatchTSTClassifier(self.args).to(self.device)

            # 计算模型参数数量
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"[OK] Model built successfully on {self.device}")
            print(f"   - Total parameters: {total_params:,}")
            print(f"   - Trainable parameters: {trainable_params:,}")
            return True

        except Exception as e:
            print(f"[ERROR] Model building failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _build_data_loaders(self):
        """Build training and testing data loaders using fixed data provider"""
        try:
            # Import FIXED classification data provider
            from data_factory_classification_fixed_real import data_provider_classification_fixed_real

            # Build data loaders for classification
            train_data, train_loader = data_provider_classification_fixed_real(
                self.args, flag='train'
            )
            test_data, test_loader = data_provider_classification_fixed_real(
                self.args, flag='test'
            )

            self.train_loader = train_loader
            self.test_loader = test_loader

            print(f"[OK] Classification data loaders built successfully")
            print(f"  Training samples: {len(train_data)}")
            print(f"  Test samples: {len(test_data)}")

            # 检查分类标签分布
            if len(train_loader) > 0:
                for i, batch_data in enumerate(train_loader):
                    if len(batch_data) == 5:
                        _, _, _, _, batch_labels = batch_data
                        unique_labels, counts = torch.unique(batch_labels, return_counts=True)
                        label_dist = dict(zip(unique_labels.cpu().numpy(), counts.cpu().numpy()))
                        print(f"  Training label distribution: {label_dist}")
                        break

            return True

        except Exception as e:
            print(f"[ERROR] Classification data loader building failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _setup_training(self):
        """Setup loss function and optimizer"""
        try:
            # Classification loss
            self.criterion = nn.CrossEntropyLoss()

            # Optimizer with weight decay
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay
            )

            # Learning rate scheduler
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(1, self.args.train_epochs // 3),
                gamma=0.5
            )

            print(f"[OK] Training setup completed")
            print(f"  Loss function: {type(self.criterion).__name__}")
            print(f"  Optimizer: {type(self.optimizer).__name__} (lr={self.args.learning_rate})")
            print(f"  Scheduler: StepLR (step_size={self.scheduler.step_size}, gamma={self.scheduler.gamma})")

            return True

        except Exception as e:
            print(f"[ERROR] Training setup failed: {e}")
            return False

    def _process_labels(self, batch_labels):
        """Process classification labels - ensure correct format and range"""
        # Handle different label formats
        if batch_labels.dim() == 1:
            processed_labels = batch_labels.long()
        elif batch_labels.dim() == 2:
            if batch_labels.size(1) == 1:
                processed_labels = batch_labels.squeeze(1).long()
            else:
                processed_labels = torch.mode(batch_labels, dim=1)[0].long()
        elif batch_labels.dim() == 3:
            processed_labels = torch.mode(batch_labels[:, :, 0], dim=1)[0].long()
        else:
            raise ValueError(f"Unexpected label dimensions: {batch_labels.shape}")

        # Validate label range
        n_classes = getattr(self.args, 'n_classes', 10)
        max_label = processed_labels.max().item()
        min_label = processed_labels.min().item()

        if max_label >= n_classes or min_label < 0:
            print(f"[WARNING] Label range issue: min={min_label}, max={max_label}, n_classes={n_classes}")
            processed_labels = torch.clamp(processed_labels, 0, n_classes - 1)

        return processed_labels

    def _calculate_metrics(self, outputs, targets, loss_value):
        """Calculate training/test metrics"""
        # Extract logits from outputs
        if isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs

        # Ensure logits are 2D: [batch_size, n_classes]
        if logits.dim() > 2:
            logits = logits.view(logits.size(0), -1, logits.size(-1))
            logits = logits.mean(dim=1)

        # Get predictions
        predictions = torch.argmax(logits, dim=1)

        # Convert to CPU for sklearn metrics
        targets_np = targets.cpu().numpy()
        predictions_np = predictions.cpu().numpy()

        # Calculate classification metrics
        accuracy = accuracy_score(targets_np, predictions_np)
        precision = precision_score(targets_np, predictions_np, average='weighted', zero_division=0)
        recall = recall_score(targets_np, predictions_np, average='weighted', zero_division=0)
        f1 = f1_score(targets_np, predictions_np, average='weighted', zero_division=0)

        # Calculate regression metrics
        loss_val = loss_value.item() if hasattr(loss_value, 'item') else float(loss_value)
        mse = loss_val
        mae = loss_val
        rmse = np.sqrt(mse)
        rse = mse / (np.var(targets_np) + 1e-8)

        metrics = {
            'classification_loss': loss_val,
            'train_accuracy' if self.model.training else 'test_accuracy': accuracy,
            'train_precision' if self.model.training else 'test_precision': precision,
            'train_recall' if self.model.training else 'test_recall': recall,
            'train_f1_score' if self.model.training else 'test_f1_score': f1,
            'train_mse' if self.model.training else 'test_mse': mse,
            'train_mae' if self.model.training else 'test_mae': mae,
            'train_rmse' if self.model.training else 'test_rmse': rmse,
            'train_rse' if self.model.training else 'test_rse': rse
        }

        return metrics

    def _save_metrics(self, metrics, experiment_name):
        """Save metrics to CSV file"""
        try:
            csv_filename = f"{self.log_dir}/PatchTST_Classifier_{self.args.data}_{self.args.pred_len}_classification_FIXED.csv"
            file_exists = os.path.exists(csv_filename)

            # Add timestamp
            metrics['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            with open(csv_filename, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = list(metrics.keys())
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                if not file_exists:
                    writer.writeheader()

                writer.writerow(metrics)
        except Exception as e:
            print(f"Warning: Could not save metrics to file: {e}")

    def train(self, experiment_name):
        """Main training function with fixed classification logic"""
        print(f"\n{'='*60}")
        print(f"Starting FIXED Training: {experiment_name}")
        print(f"Dataset: {self.args.data}, Prediction Length: {self.args.pred_len}")
        print(f"Epochs: {self.args.train_epochs}, Batch Size: {self.args.batch_size}")
        print(f"Classification Method: {self.args.classification_method}")
        print(f"{'='*60}")

        try:
            # Build components
            if not self._build_model():
                return None, None

            if not self._build_data_loaders():
                return None, None

            if not self._setup_training():
                return None, None

            # Training loop
            training_history = []
            best_loss = float('inf')
            best_acc = 0.0
            patience_counter = 0

            for epoch in range(self.args.train_epochs):
                self.model.train()
                epoch_loss = 0.0
                num_batches = 0
                all_predictions = []
                all_targets = []

                # Training batches
                for batch_idx, batch_data in enumerate(self.train_loader):
                    try:
                        # Handle different data loader formats
                        if len(batch_data) == 4:
                            batch_x, batch_y, batch_x_mark, batch_labels = batch_data
                        else:
                            batch_x, batch_y, batch_x_mark, batch_y_mark, batch_labels = batch_data

                        # Move data to device
                        batch_x = batch_x.float().to(self.device)
                        batch_labels = self._process_labels(batch_labels).to(self.device)

                        # Forward pass
                        self.optimizer.zero_grad()
                        outputs = self.model(batch_x)

                        # Calculate loss
                        if isinstance(outputs, tuple):
                            logits = outputs[0]
                            vq_loss = outputs[1] if len(outputs) > 1 else 0

                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            classification_loss = self.criterion(logits, batch_labels)
                            total_loss = classification_loss + self.args.vq_loss_weight * vq_loss
                        else:
                            logits = outputs
                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            total_loss = self.criterion(logits, batch_labels)
                            classification_loss = total_loss

                        # Backward pass
                        total_loss.backward()

                        # Gradient clipping to prevent exploding gradients
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                        self.optimizer.step()

                        # Collect metrics
                        epoch_loss += classification_loss.item()
                        num_batches += 1

                        # Store predictions for accuracy calculation
                        if logits.dim() > 2:
                            logits = logits.view(logits.size(0), -1, logits.size(-1))
                            logits = logits.mean(dim=1)

                        predictions = torch.argmax(logits, dim=1)
                        all_predictions.extend(predictions.cpu().numpy())
                        all_targets.extend(batch_labels.cpu().numpy())

                    except Exception as batch_error:
                        print(f"Error in batch {batch_idx}: {batch_error}")
                        continue

                # Calculate epoch metrics
                if num_batches > 0:
                    avg_loss = epoch_loss / num_batches

                    # Calculate accuracy using all predictions
                    accuracy = accuracy_score(all_targets, all_predictions)
                    f1 = f1_score(all_targets, all_predictions, average='weighted', zero_division=0)

                    epoch_metrics = {
                        'epoch': epoch + 1,
                        'classification_loss': avg_loss,
                        'train_accuracy': accuracy,
                        'train_f1_score': f1,
                        'learning_rate': self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.args.learning_rate
                    }

                    # Save metrics
                    self._save_metrics(epoch_metrics, experiment_name)
                    training_history.append(epoch_metrics)

                    # Print progress
                    print(f"Epoch {epoch+1:3d}/{self.args.train_epochs} | "
                          f"Loss: {avg_loss:.6f} | "
                          f"Acc: {accuracy:.4f} | "
                          f"F1: {f1:.4f} | "
                          f"LR: {epoch_metrics['learning_rate']:.6f}")

                    # Update best metrics
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        patience_counter = 0
                        # Save best model
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'loss': avg_loss,
                            'accuracy': accuracy,
                            'metrics': epoch_metrics,
                            'args': self.args
                        }, os.path.join(self.checkpoints_dir, f"{experiment_name}_best.pt"))
                    else:
                        patience_counter += 1

                    if accuracy > best_acc:
                        best_acc = accuracy

                # Learning rate scheduling
                self.scheduler.step()

                # Early stopping check
                if patience_counter >= self.args.patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break

            print(f"\n[OK] Training completed successfully!")
            print(f"[OK] Best Loss: {best_loss:.6f}")
            print(f"[OK] Best Accuracy: {best_acc:.4f}")

            return self.model, training_history

        except Exception as e:
            print(f"[ERROR] Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None, None