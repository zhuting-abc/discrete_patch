import numpy as np
import torch
import matplotlib.pyplot as plt
import time
import os

plt.switch_backend('agg')


def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == '3':
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate*0.1}
    elif args.lradj == '4':
        lr_adjust = {epoch: args.learning_rate if epoch < 15 else args.learning_rate*0.1}
    elif args.lradj == '5':
        lr_adjust = {epoch: args.learning_rate if epoch < 25 else args.learning_rate*0.1}
    elif args.lradj == '6':
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate*0.1}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout: print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    """
    Early stopping to stop the training when a monitored metric has stopped improving.
    """
    def __init__(self, patience=7, verbose=False, delta=0, mode='min', metric='loss'):
        """
        Args:
            patience: How long to wait after last time validation loss improved.
            verbose: If True, prints a message for each validation loss improvement.
            delta: Minimum change in the monitored quantity to qualify as an improvement.
            mode: 'min' for loss minimization, 'max' for metric maximization
            metric: Name of the metric being monitored
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.mode = mode
        self.metric = metric

        # Set comparison function based on mode
        if mode == 'max':
            self.compare = lambda x, y: x > y  # For metrics like accuracy
            self.best_score = -np.Inf
        else:
            self.compare = lambda x, y: x < y  # For loss minimization
            self.best_score = np.Inf

    def __call__(self, val_score, model, path):
        score = val_score

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_score, model, path)
        elif self.compare(score, self.best_score + self.delta):
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_score, model, path)
            self.counter = 0

    def save_checkpoint(self, val_score, model, path):
        '''Saves model when validation score improve.'''
        if self.verbose:
            if self.mode == 'max':
                print(f'Validation {self.metric} increased ({self.val_loss_min:.6f} --> {val_score:.6f}).  Saving model ...')
            else:
                print(f'Validation {self.metric} decreased ({self.val_loss_min:.6f} --> {val_score:.6f}).  Saving model ...')

        # Use torch.save with model state dict only
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_score if self.mode == 'min' else self.val_loss_min


def load_model_checkpoint(model, checkpoint_path, optimizer=None, device='cpu', load_optimizer=True):
    """
    Load model checkpoint

    Args:
        model: The model to load weights into
        checkpoint_path: Path to the checkpoint file
        optimizer: Optimizer to load state into (if load_optimizer=True)
        device: Device to load the checkpoint on
        load_optimizer: Whether to load optimizer state

    Returns:
        Dictionary with checkpoint information
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    # Load optimizer state if available and requested
    if load_optimizer and optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Return checkpoint info
    info = {
        'epoch': checkpoint.get('epoch', 0),
        'loss': checkpoint.get('loss', 0.0),
        'metrics': checkpoint.get('metrics', {}),
        'checkpoint_path': checkpoint_path
    }

    print(f"Loaded checkpoint from {checkpoint_path}")
    if info['epoch'] > 0:
        print(f"Epoch: {info['epoch']}, Loss: {info['loss']:.6f}")

    return info


class StandardScaler:
    """
    Standard the input data for classification tasks
    """
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, data):
        self.mean = data.mean()
        self.std = data.std()

    def transform(self, data):
        if self.mean is None:
            self.fit(data)
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


class ClassificationRecorder:
    """
    Record training history for classification tasks
    """
    def __init__(self):
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []
        self.train_precision = []
        self.val_precision = []
        self.train_recall = []
        self.val_recall = []
        self.train_f1 = []
        self.val_f1 = []

    def add_train_record(self, loss, acc, precision, recall, f1):
        self.train_loss.append(loss)
        self.train_acc.append(acc)
        self.train_precision.append(precision)
        self.train_recall.append(recall)
        self.train_f1.append(f1)

    def add_val_record(self, loss, acc, precision, recall, f1):
        self.val_loss.append(loss)
        self.val_acc.append(acc)
        self.val_precision.append(precision)
        self.val_recall.append(recall)
        self.val_f1.append(f1)

    def plot_learning_curves(self, save_path=None):
        """
        Plot learning curves for training and validation
        """
        epochs = range(1, len(self.train_loss) + 1)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Loss curves
        ax1.plot(epochs, self.train_loss, 'b-', label='Training Loss')
        ax1.plot(epochs, self.val_loss, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        # Accuracy curves
        ax2.plot(epochs, self.train_acc, 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.val_acc, 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)

        # Precision curves
        ax3.plot(epochs, self.train_precision, 'b-', label='Training Precision')
        ax3.plot(epochs, self.val_precision, 'r-', label='Validation Precision')
        ax3.set_title('Training and Validation Precision')
        ax3.set_xlabel('Epochs')
        ax3.set_ylabel('Precision')
        ax3.legend()
        ax3.grid(True)

        # F1 Score curves
        ax4.plot(epochs, self.train_f1, 'b-', label='Training F1 Score')
        ax4.plot(epochs, self.val_f1, 'r-', label='Validation F1 Score')
        ax4.set_title('Training and Validation F1 Score')
        ax4.set_xlabel('Epochs')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        ax4.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Learning curves saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def get_best_metrics(self):
        """
        Get best validation metrics
        """
        if not self.val_acc:
            return {}

        best_epoch = np.argmax(self.val_acc)
        return {
            'best_epoch': best_epoch + 1,
            'best_val_acc': self.val_acc[best_epoch],
            'val_acc_at_best': self.val_acc[best_epoch],
            'val_precision_at_best': self.val_precision[best_epoch] if self.val_precision else 0,
            'val_recall_at_best': self.val_recall[best_epoch] if self.val_recall else 0,
            'val_f1_at_best': self.val_f1[best_epoch] if self.val_f1 else 0,
            'train_acc_at_best': self.train_acc[best_epoch] if self.train_acc else 0
        }


def create_classification_report(y_true, y_pred, class_names=None):
    """
    Create a detailed classification report

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of the classes

    Returns:
        Dictionary with classification metrics
    """
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns

    # Basic metrics
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    return {
        'classification_report': report,
        'confusion_matrix': cm,
        'accuracy': report['accuracy'],
        'macro_avg': report['macro avg'],
        'weighted_avg': report['weighted avg']
    }


def visualize_confusion_matrix(y_true, y_pred, class_names=None, save_path=None):
    """
    Visualize confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of the classes
        save_path: Path to save the visualization
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == "__main__":
    # Test Classification Tools
    print("Testing Classification Tools")

    # Test EarlyStopping
    early_stopping = EarlyStopping(patience=3, mode='max', metric='accuracy')
    print("EarlyStopping created successfully")

    # Test ClassificationRecorder
    recorder = ClassificationRecorder()
    recorder.add_train_record(0.5, 0.8, 0.75, 0.70, 0.72)
    recorder.add_val_record(0.6, 0.82, 0.78, 0.73, 0.75)
    best_metrics = recorder.get_best_metrics()
    print(f"Best validation accuracy: {best_metrics.get('best_val_acc', 0):.4f}")

    print("All tests completed successfully!")