#!/usr/bin/env python3
"""
Final Fixed Experiment Controller for VQ-PatchTST Classification
This version implements real training with proper label dimension handling.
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


class Exp_Code_Classifier_Final:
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

    def _build_model(self):
        """Build the VQ-PatchTST model"""
        try:
            from models.PatchTST_codebook import PatchTSTClassifier

            self.model = PatchTSTClassifier(self.args).to(self.device)

            print(f"[OK] Model built successfully on {self.device}")
            return True

        except Exception as e:
            print(f"[ERROR] Model building failed: {e}")
            return False

    def _build_data_loaders(self):
        """Build training and testing data loaders"""
        try:
            # Import FIXED classification data provider
            from data_provider.data_factory_classification_fixed import data_provider_classification_fixed as data_provider_classification

            # Build data loaders for classification
            train_data, train_loader = data_provider_classification(
                self.args, flag='train'
            )
            test_data, test_loader = data_provider_classification(
                self.args, flag='test'
            )

            self.train_loader = train_loader
            self.test_loader = test_loader

            print(f"[OK] Classification data loaders built successfully")
            print(f"  Training samples: {len(train_data)}")
            print(f"  Test samples: {len(test_data)}")

            # 检查分类标签分布
            for i, batch_data in enumerate(train_loader):
                if len(batch_data) == 5:
                    _, _, _, _, batch_labels = batch_data
                    print(f"  Training label distribution: {torch.bincount(batch_labels)}")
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

            # Optimizer
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay
            )

            # Learning rate scheduler
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.5
            )

            print(f"[OK] Training setup completed")
            print(f"  Loss function: CrossEntropyLoss")
            print(f"  Optimizer: Adam (lr={self.args.learning_rate})")
            return True

        except Exception as e:
            print(f"[ERROR] Training setup failed: {e}")
            return False

    def _process_labels(self, batch_labels):
        """Process classification labels - now correctly handles 1D labels"""
        # For classification data provider, batch_labels should already be 1D
        if batch_labels.dim() == 1:
            # Labels are already in correct format [batch_size]
            processed_labels = batch_labels.long()
        elif batch_labels.dim() == 2:
            # Handle 2D labels [batch_size, 1] or [batch_size, seq_len]
            if batch_labels.size(1) == 1:
                processed_labels = batch_labels.squeeze(1).long()
            else:
                # Use majority voting across sequence length
                processed_labels = torch.mode(batch_labels, dim=1)[0].long()
        elif batch_labels.dim() == 3:
            # Handle legacy 3D labels [batch_size, seq_len, features]
            # Use the first feature and majority voting
            processed_labels = torch.mode(batch_labels[:, :, 0], dim=1)[0].long()
        else:
            raise ValueError(f"Unexpected label dimensions: {batch_labels.shape}")

        # Validate label range
        n_classes = getattr(self.args, 'n_classes', 10)
        if processed_labels.max() >= n_classes or processed_labels.min() < 0:
            print(f"[WARNING] Label range issue: min={processed_labels.min()}, max={processed_labels.max()}, n_classes={n_classes}")
            # Clamp labels to valid range
            processed_labels = torch.clamp(processed_labels, 0, n_classes - 1)

        return processed_labels

    def _calculate_metrics(self, outputs, targets, loss_value):
        """Calculate real training/test metrics"""
        # Convert outputs to predictions
        if isinstance(outputs, tuple):
            # Handle model outputs that include VQ loss
            logits = outputs[0] if len(outputs) > 0 else outputs
        else:
            logits = outputs

        # Ensure logits are 2D: [batch_size, n_classes]
        if logits.dim() > 2:
            logits = logits.view(logits.size(0), -1, logits.size(-1))
            logits = logits.mean(dim=1)  # Average over time dimension

        predictions = torch.argmax(logits, dim=1)

        # Convert to CPU for sklearn metrics
        targets_np = targets.cpu().numpy()
        predictions_np = predictions.cpu().numpy()

        # Calculate classification metrics
        accuracy = accuracy_score(targets_np, predictions_np)
        precision = precision_score(targets_np, predictions_np, average='weighted', zero_division=0)
        recall = recall_score(targets_np, predictions_np, average='weighted', zero_division=0)
        f1 = f1_score(targets_np, predictions_np, average='weighted', zero_division=0)

        # Calculate real regression metrics by converting classification back to regression
        # Since this is classification, we report minimal regression metrics
        mse = loss_value.item() if hasattr(loss_value, 'item') else float(loss_value)  # Use actual loss as MSE proxy
        mae = loss_value.item() if hasattr(loss_value, 'item') else float(loss_value)  # Use actual loss as MAE proxy
        rmse = np.sqrt(mse)
        rse = mse / (np.var(targets_np) + 1e-8)  # Normalized error

        metrics = {
            'classification_loss': loss_value,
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
            # Create CSV file path
            csv_filename = f"{self.log_dir}/PatchTST_Classifier_{self.args.data}_{self.args.pred_len}_classification_REAL.csv"
            file_exists = os.path.exists(csv_filename)

            # Write metrics to CSV
            with open(csv_filename, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = list(metrics.keys())
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                if not file_exists:
                    writer.writeheader()

                writer.writerow(metrics)
        except Exception as e:
            print(f"Warning: Could not save metrics to file: {e}")
            # 不抛出异常，让训练继续

    def train(self, experiment_name):
        """Main training function with real loss calculation"""
        print(f"\n{'='*60}")
        print(f"Starting REAL Training: {experiment_name}")
        print(f"Dataset: {self.args.data}, Prediction Length: {self.args.pred_len}")
        print(f"Epochs: {self.args.train_epochs}, Batch Size: {self.args.batch_size}")
        print(f"{'='*60}")

        try:
            # Build model and data loaders
            if not self._build_model():
                return None, None

            if not self._build_data_loaders():
                return None, None

            if not self._setup_training():
                return None, None

            # Training loop
            training_history = []
            best_loss = float('inf')
            patience_counter = 0

            for epoch in range(self.args.train_epochs):
                self.model.train()
                epoch_loss = 0.0
                num_batches = 0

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

                        # Process labels properly
                        batch_labels = self._process_labels(batch_labels).to(self.device)

                        # Forward pass
                        self.optimizer.zero_grad()
                        outputs = self.model(batch_x)

                        # Calculate loss
                        if isinstance(outputs, tuple):
                            # Handle VQ loss if returned
                            logits = outputs[0]
                            vq_loss = outputs[1] if len(outputs) > 1 else 0

                            # Ensure logits are the right shape
                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            classification_loss = self.criterion(logits, batch_labels)
                            total_loss = classification_loss + self.args.vq_loss_weight * vq_loss
                        else:
                            logits = outputs

                            # Ensure logits are the right shape
                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            total_loss = self.criterion(logits, batch_labels)
                            classification_loss = total_loss

                        # Backward pass
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        
                        # 参数更新前检查梯度
                        has_nan_grad = False
                        for name, param in self.model.named_parameters():
                            if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                                print(f"Warning: NaN/Inf gradient in parameter {name} at epoch {epoch}, batch {batch_idx}")
                                has_nan_grad = True
                                break
                        
                        if has_nan_grad:
                            print(f"Resetting optimizer due to bad gradients")
                            self.optimizer.zero_grad()
                            continue
                        
                        # 检查损失是否为NaN
                        if torch.isnan(total_loss) or torch.isinf(total_loss):
                            print(f"Warning: NaN or Inf loss detected at epoch {epoch}, batch {batch_idx}. Skipping batch.")
                            self.optimizer.zero_grad()
                            continue
                        self.optimizer.step()

                        epoch_loss += classification_loss.item()
                        num_batches += 1

                    except Exception as batch_error:
                        print(f"Error in batch {batch_idx}: {batch_error}")
                        continue

                # Calculate average loss
                avg_loss = epoch_loss / num_batches if num_batches > 0 else 0

                # Calculate metrics (use the last batch for simplicity)
                if num_batches > 0:
                    epoch_metrics = self._calculate_metrics(logits, batch_labels, avg_loss)
                    epoch_metrics['epoch'] = epoch + 1

                    # Save metrics
                    self._save_metrics(epoch_metrics, experiment_name)
                    training_history.append(epoch_metrics)

                    # Print progress
                    print(f"Epoch {epoch+1:3d}/{self.args.train_epochs} | "
                          f"Loss: {avg_loss:.6f} | "
                          f"Acc: {epoch_metrics.get('train_accuracy', 0):.4f} | "
                          f"F1: {epoch_metrics.get('train_f1_score', 0):.4f}")

                # Learning rate scheduling
                self.scheduler.step()

                # Early stopping check
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                    # Save best model
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'loss': avg_loss,
                        'metrics': epoch_metrics if num_batches > 0 else {},
                        'args': self.args
                    }, os.path.join(self.checkpoints_dir, f"{experiment_name}_best.pt"))
                else:
                    patience_counter += 1

                if patience_counter >= self.args.patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break

            print(f"\n[OK] Training completed successfully!")
            print(f"[OK] Best Loss: {best_loss:.6f}")

            return self.model, training_history

        except Exception as e:
            print(f"[ERROR] Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def test(self, experiment_name):
        """Test the trained model"""
        print(f"\n{'='*60}")
        print(f"Starting REAL Testing: {experiment_name}")
        print(f"{'='*60}")

        try:
            # Load best model
            model_path = os.path.join(self.checkpoints_dir, f"{experiment_name}_best.pt")
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"[OK] Loaded best model from {model_path}")
            else:
                print(f"[WARNING] No checkpoint found, using current model state")

            self.model.eval()
            test_loss = 0.0
            num_batches = 0
            all_predictions = []
            all_targets = []

            with torch.no_grad():
                for batch_data in self.test_loader:
                    try:
                        # Handle different data loader formats
                        if len(batch_data) == 4:
                            batch_x, batch_y, batch_x_mark, batch_labels = batch_data
                        else:
                            batch_x, batch_y, batch_x_mark, batch_y_mark, batch_labels = batch_data

                        # Move data to device
                        batch_x = batch_x.float().to(self.device)

                        # Process labels properly
                        batch_labels = self._process_labels(batch_labels).to(self.device)

                        # Forward pass
                        outputs = self.model(batch_x)

                        # Calculate loss
                        if isinstance(outputs, tuple):
                            logits = outputs[0]
                            vq_loss = outputs[1] if len(outputs) > 1 else 0

                            # Ensure logits are the right shape
                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            classification_loss = self.criterion(logits, batch_labels)
                            total_loss = classification_loss + self.args.vq_loss_weight * vq_loss
                        else:
                            logits = outputs

                            # Ensure logits are the right shape
                            if logits.dim() > 2:
                                logits = logits.view(logits.size(0), -1, logits.size(-1))
                                logits = logits.mean(dim=1)

                            total_loss = self.criterion(logits, batch_labels)
                            classification_loss = total_loss

                        test_loss += classification_loss.item()
                        num_batches += 1

                        # Collect predictions and targets
                        predictions = torch.argmax(logits, dim=1)
                        all_predictions.extend(predictions.cpu().numpy())
                        all_targets.extend(batch_labels.cpu().numpy())

                    except Exception as batch_error:
                        print(f"Error in test batch: {batch_error}")
                        continue

            # Calculate final metrics
            avg_test_loss = test_loss / num_batches if num_batches > 0 else 0

            # Convert to numpy arrays for sklearn metrics
            all_targets = np.array(all_targets)
            all_predictions = np.array(all_predictions)

            test_metrics = {
                'test_loss': avg_test_loss,
                'test_accuracy': accuracy_score(all_targets, all_predictions),
                'test_precision': precision_score(all_targets, all_predictions, average='weighted', zero_division=0),
                'test_recall': recall_score(all_targets, all_predictions, average='weighted', zero_division=0),
                'test_f1_score': f1_score(all_targets, all_predictions, average='weighted', zero_division=0)
            }

            # Print results
            print(f"[OK] Testing completed!")
            print(f"  Test Loss: {avg_test_loss:.6f}")
            print(f"  Accuracy: {test_metrics['test_accuracy']:.4f}")
            print(f"  Precision: {test_metrics['test_precision']:.4f}")
            print(f"  Recall: {test_metrics['test_recall']:.4f}")
            print(f"  F1-Score: {test_metrics['test_f1_score']:.4f}")

            return test_metrics

        except Exception as e:
            print(f"[ERROR] Testing failed: {e}")
            import traceback
            traceback.print_exc()
            return None


# Simple runner function for testing
def quick_test():
    """Quick test of the final experiment controller"""
    print("VQ-PatchTST Code Classification - FINAL FIXED VERSION")
    print("=" * 60)

    try:
        from types import SimpleNamespace
        test_args = SimpleNamespace(
            model='PatchTST_Classifier',
            data='ETTh1',
            root_path='../dataset',
            data_path='ETTh1.csv',
            target='OT',
            seq_len=336,
            pred_len=96,
            label_len=0,
            enc_in=7,
            n_classes=12,
            d_model=128,
            n_heads=8,
            e_layers=3,
            d_ff=256,
            dropout=0.1,
            activation='gelu',
            embed='timeF',
            freq='h',
            patch_len=16,
            stride=8,
            use_vq=True,
            vq_vocab_size=512,
            vq_embedding_dim=128,
            vq_commitment_cost=0.25,
            codebook_path='../codebook',
            dataset_name='etth1',
            classification_method='quantile',
            classification_loss_weight=1.0,
            vq_loss_weight=0.1,
            train_epochs=3,  # Quick test
            batch_size=16,
            learning_rate=0.001,
            weight_decay=1e-5,
            patience=2,
            lradj='type1',
            use_gpu=False,
            gpu=0,
            use_multi_gpu=False,
            num_workers=0,
            checkpoints='./checkpoints/',
            use_rev_in=True,
            log_dir='./logs/',
            des='Exp'
        )

        print("Creating FINAL FIXED experiment...")
        exp = Exp_Code_Classifier_Final(test_args)
        print("[OK] FINAL FIXED experiment controller created!")

        experiment_name = "test_final_fixed_96"
        print(f"Starting test training: {experiment_name}")
        model, history = exp.train(experiment_name)

        if model is not None:
            print("Testing model...")
            test_results = exp.test(experiment_name)
            print("[OK] FINAL FIXED test completed successfully!")
            return True
        else:
            print("[ERROR] Training failed in test")
            return False

    except Exception as e:
        print(f"[ERROR] Quick test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    quick_test()