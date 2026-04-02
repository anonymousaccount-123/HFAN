import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    f1_score, matthews_corrcoef, confusion_matrix
)


def calculate_metrics(y_true, y_pred, y_prob, num_classes=3):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    res = {
        'ACC': accuracy_score(y_true, y_pred),
        'Balanced_ACC': balanced_accuracy_score(y_true, y_pred),
        'MCC': matthews_corrcoef(y_true, y_pred),
        'F1': f1_score(y_true, y_pred, average='macro'),
    }
    try:
        res['AUC'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except Exception:
        res['AUC'] = float('nan')

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    per_class_recall, per_class_specificity = [], []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - (tp + fn + fp)
        res[f'Recall_{i}'] = float(tp / (tp + fn + 1e-6))
        per_class_recall.append(res[f'Recall_{i}'])
        per_class_specificity.append(float(tn / (tn + fp + 1e-6)))

    res['Sensitivity'] = float(np.mean(per_class_recall))
    res['Specificity'] = float(np.mean(per_class_specificity))
    return res, cm


def plot_curves(history, fold, save_dir):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax[0].set_title(f'Fold {fold} Loss')
    ax[0].set_xlabel('Epoch')
    ax[0].legend()
    ax[1].plot(epochs, history['train_b_acc'], 'b-', label='Train B-Acc')
    ax[1].plot(epochs, history['val_b_acc'], 'r-', label='Val B-Acc')
    ax[1].set_title(f'Fold {fold} Balanced Acc')
    ax[1].set_xlabel('Epoch')
    ax[1].legend()
    plt.savefig(os.path.join(save_dir, f'Fold_{fold}_Curves.png'))
    plt.close()
