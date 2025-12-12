import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns


# ===============================
# Regression Metrics (for reference)
# ===============================

def RSE(pred, true):
    """Relative Squared Error"""
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    """Correlation Coefficient"""
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    d += 1e-12
    return 0.01*(u / d).mean(-1)


def MAE(pred, true):
    """Mean Absolute Error"""
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    """Mean Squared Error"""
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    """Root Mean Squared Error"""
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    """Mean Absolute Percentage Error"""
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    """Mean Squared Percentage Error"""
    return np.mean(np.square((pred - true) / true))


# ===============================
# Classification Metrics
# ===============================

def classification_metrics(y_true, y_pred, y_prob=None, average='weighted'):
    """
    Calculate comprehensive classification metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for AUC calculation)
        average: Averaging method for multi-class metrics ('weighted', 'macro', 'micro')

    Returns:
        Dictionary of classification metrics
    """
    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

    # Add AUC if probabilities are provided
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:  # Binary classification
                auc = roc_auc_score(y_true, y_prob[:, 1])
                metrics['auc'] = auc
            else:  # Multi-class classification
                auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average=average)
                metrics['auc'] = auc
        except:
            metrics['auc'] = None

    # Add confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm

    # Per-class metrics
    try:
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics['classification_report'] = report
    except:
        metrics['classification_report'] = None

    return metrics


def multiclass_accuracy(y_true, y_pred):
    """Calculate multi-class accuracy"""
    return np.mean(y_true == y_pred)


def balanced_accuracy(y_true, y_pred):
    """Calculate balanced accuracy (average of recall for each class)"""
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y_true, y_pred)


def cohen_kappa(y_true, y_pred):
    """Calculate Cohen's Kappa score"""
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(y_true, y_pred)


def matthews_corrcoef(y_true, y_pred):
    """Calculate Matthews Correlation Coefficient"""
    from sklearn.metrics import matthews_corrcoef
    return matthews_corrcoef(y_true, y_pred)


# ===============================
# VQ-specific Metrics
# ===============================

def vq_quantization_metrics(z, embeddings):
    """
    Calculate VQ quantization metrics

    Args:
        z: Input embeddings [batch_size, embedding_dim]
        embeddings: Codebook embeddings [vocab_size, embedding_dim]

    Returns:
        Dictionary of VQ metrics
    """
    with torch.no_grad():
        # Calculate distances
        distances = torch.sum(z ** 2, dim=1, keepdim=True) + \
                   torch.sum(embeddings ** 2, dim=1) - \
                   2 * torch.matmul(z, embeddings.t())

        # Get nearest embeddings
        encoding_indices = torch.argmin(distances, dim=1)
        encodings = torch.zeros(z.size(0), embeddings.size(0), device=z.device)
        encodings.scatter_(1, encoding_indices.unsqueeze(1), 1)

        # Quantized vectors
        quantized = torch.matmul(encodings, embeddings)

        # Calculate metrics
        quantization_error = torch.mean((z.detach() - quantized) ** 2).item()

        # Usage rate
        usage_rate = torch.sum(encodings > 0).float() / embeddings.size(0)

        # Perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10))).item()

        # Active codes
        active_codes = torch.sum(torch.sum(encodings, dim=0) > 0).item()

        return {
            'quantization_error': quantization_error,
            'usage_rate': usage_rate.item(),
            'perplexity': perplexity,
            'active_codes': active_codes,
            'total_codes': embeddings.size(0)
        }


def codebook_utilization(z, embeddings, threshold=0.01):
    """
    Calculate codebook utilization metrics

    Args:
        z: Input embeddings [batch_size, embedding_dim]
        embeddings: Codebook embeddings [vocab_size, embedding_dim]
        threshold: Minimum usage frequency to consider a code as "utilized"

    Returns:
        Dictionary of utilization metrics
    """
    with torch.no_grad():
        # Calculate distances and get indices
        distances = torch.sum(z ** 2, dim=1, keepdim=True) + \
                   torch.sum(embeddings ** 2, dim=1) - \
                   2 * torch.matmul(z, embeddings.t())

        encoding_indices = torch.argmin(distances, dim=1)

        # Count usage frequency
        vocab_size = embeddings.size(0)
        usage_counts = torch.zeros(vocab_size, device=z.device)
        for idx in encoding_indices:
            usage_counts[idx] += 1

        # Calculate utilization metrics
        total_samples = len(encoding_indices)
        usage_frequency = usage_counts.float() / total_samples
        utilized_codes = torch.sum(usage_frequency > threshold).item()
        utilization_rate = utilized_codes / vocab_size

        # Entropy of usage distribution
        usage_probs = usage_counts.float() / total_samples
        usage_probs = usage_probs[usage_probs > 0]  # Remove zero probabilities
        entropy = -torch.sum(usage_probs * torch.log(usage_probs + 1e-10)).item()

        return {
            'total_codes': vocab_size,
            'utilized_codes': utilized_codes,
            'utilization_rate': utilization_rate,
            'entropy': entropy,
            'usage_frequency': usage_frequency.cpu().numpy(),
            'max_usage': torch.max(usage_counts).item(),
            'min_usage': torch.min(usage_counts).item(),
            'mean_usage': torch.mean(usage_counts.float()).item(),
            'std_usage': torch.std(usage_counts.float()).item()
        }


# ===============================
# Visualization Functions
# ===============================

def plot_confusion_matrix(y_true, y_pred, class_names=None, normalize=True,
                         title='Confusion Matrix', figsize=(8, 6), save_path=None):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of the classes
        normalize: Whether to normalize the confusion matrix
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'

    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_roc_curve(y_true, y_prob, class_names=None, figsize=(8, 6), save_path=None):
    """
    Plot ROC curves for multi-class classification

    Args:
        y_true: True labels
        y_prob: Predicted probabilities [n_samples, n_classes]
        class_names: Names of the classes
        figsize: Figure size
        save_path: Path to save the plot
    """
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc

    # Binarize labels for multi-class ROC
    n_classes = y_prob.shape[1]
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    plt.figure(figsize=figsize)

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        class_name = class_names[i] if class_names else f'Class {i}'
        plt.plot(fpr, tpr, lw=2, label=f'{class_name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_precision_recall_curve(y_true, y_prob, class_names=None, figsize=(8, 6), save_path=None):
    """
    Plot Precision-Recall curves for multi-class classification

    Args:
        y_true: True labels
        y_prob: Predicted probabilities [n_samples, n_classes]
        class_names: Names of the classes
        figsize: Figure size
        save_path: Path to save the plot
    """
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import precision_recall_curve, average_precision_score

    # Binarize labels for multi-class PR curve
    n_classes = y_prob.shape[1]
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    plt.figure(figsize=figsize)

    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        avg_precision = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        class_name = class_names[i] if class_names else f'Class {i}'
        plt.plot(recall, precision, lw=2, label=f'{class_name} (AP = {avg_precision:.2f})')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_training_curves(train_metrics, val_metrics=None, metric_name='Loss',
                         title='Training Curves', figsize=(10, 6), save_path=None):
    """
    Plot training curves with optional validation metrics

    Args:
        train_metrics: Training metric values
        val_metrics: Validation metric values (optional)
        metric_name: Name of the metric
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
    """
    epochs = range(1, len(train_metrics) + 1)

    plt.figure(figsize=figsize)
    plt.plot(epochs, train_metrics, 'b-', label=f'Train {metric_name}')

    if val_metrics is not None:
        plt.plot(epochs, val_metrics, 'r-', label=f'Val {metric_name}')

    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == "__main__":
    # Test Classification Metrics
    print("Testing Classification Metrics")

    # Test basic classification metrics
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 2, 1, 0, 0, 1]

    metrics = classification_metrics(y_true, y_pred)
    print("Basic metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    # Test VQ metrics
    z = torch.randn(100, 64)
    embeddings = torch.randn(256, 64) * 0.1
    vq_metrics = vq_quantization_metrics(z, embeddings)
    print(f"\nVQ Metrics:")
    print(f"  Perplexity: {vq_metrics['perplexity']:.4f}")
    print(f"  Usage rate: {vq_metrics['usage_rate']:.4f}")
    print(f"  Quantization error: {vq_metrics['quantization_error']:.4f}")

    print("\nAll tests completed successfully!")