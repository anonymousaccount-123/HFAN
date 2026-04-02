"""
HFAN — Pathology-guided Feature Augmentation Network
Train with 5-fold stratified cross-validation.

Usage:
    python train.py
    python train.py --backbone resnet18_imagenet --output_dir results/pfan
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from data import DukeDataset
from models import HFAN, get_backbone
from utils import (
    augment_batch,
    calculate_metrics,
    orthogonal_loss,
    pathology_conditional_contrastive_loss,
    plot_curves,
    rsg_generate_syn_features,
    update_head_center_ema,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',   default=os.path.join(BASE_DIR, '..', 'processed_npz'))
    p.add_argument('--csv_path',    default=os.path.join(BASE_DIR, '..', 'merged.csv'))
    p.add_argument('--output_dir',  default=os.path.join(BASE_DIR, 'results'))
    p.add_argument('--num_classes', type=int,   default=3)
    p.add_argument('--batch_size',  type=int,   default=8)
    p.add_argument('--num_epochs',  type=int,   default=200)
    p.add_argument('--patience',    type=int,   default=50)
    p.add_argument('--lr',          type=float, default=3e-5)
    p.add_argument('--n_folds',     type=int,   default=5)
    p.add_argument('--seed',        type=int,   default=42)
    # Model
    p.add_argument('--z_dim',               type=int,   default=256)
    p.add_argument('--num_patho_classes',   type=int,   default=2)
    p.add_argument('--patho_missing_value', type=int,   default=-1)
    # Pathology supervision
    p.add_argument('--lambda_orth', type=float, default=0.01)
    p.add_argument('--lambda_cc',   type=float, default=0.02)
    # RSG
    p.add_argument('--use_rsg',            type=int,   default=1)
    p.add_argument('--use_ce_weight',      type=int,   default=1)
    p.add_argument('--head_class',         type=int,   default=0)
    p.add_argument('--rsg_gamma',          type=float, default=1.5)
    p.add_argument('--rsg_lambda',         type=float, default=1.0)
    p.add_argument('--rsg_start_epoch',    type=int,   default=30)
    p.add_argument('--rsg_syn_per_tail',   type=int,   default=2)
    p.add_argument('--rsg_center_momentum',type=float, default=0.9)
    # Backbone
    p.add_argument('--backbone', default='resnet18_imagenet',
                   choices=['resnet18_imagenet', 'resnet50_radimagenet',
                            'dinov2_vits14', 'dinov2_vitb14'])
    p.add_argument('--radimagenet_weights', default=None)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_fold(fold, train_df, val_df, args, device):
    train_ds = DukeDataset(train_df, args.data_root, args.patho_missing_value)
    val_ds   = DukeDataset(val_df,   args.data_root, args.patho_missing_value)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    encoder = get_backbone(args.backbone, args.radimagenet_weights)
    model = HFAN(
        encoder=encoder,
        encoder_feat_dim=encoder.feat_dim,
        z_dim=args.z_dim,
        num_patho_classes=args.num_patho_classes,
        num_molecular=args.num_classes,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.use_ce_weight:
        weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_df['MolSubtype'].values),
            y=train_df['MolSubtype'].values.astype(int),
        )
        class_weights = torch.ones(args.num_classes)
        for i, cls in enumerate(np.unique(train_df['MolSubtype'].values)):
            class_weights[int(cls)] = weights[i]
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'val_loss': [], 'train_b_acc': [], 'val_b_acc': []}
    best_val_b_acc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.output_dir, f'best_model_fold{fold}.pth')

    for epoch in range(args.num_epochs):
        model.train()
        train_losses, all_preds, all_labels = [], [], []

        for imgs, y_p, y_m in train_loader:
            imgs, y_p, y_m = imgs.to(device), y_p.to(device), y_m.to(device)
            imgs = augment_batch(imgs)
            optimizer.zero_grad()

            feat, z_p, z_m, y_m_hat = model(imgs, y_p, return_feat512=True)

            loss = criterion(y_m_hat, y_m)

            valid_mask = (y_p != args.patho_missing_value)
            if valid_mask.sum() >= 2:
                loss = loss + args.lambda_orth * orthogonal_loss(z_p[valid_mask], z_m[valid_mask])
                loss = loss + args.lambda_cc * pathology_conditional_contrastive_loss(
                    z_m[valid_mask], y_p[valid_mask], y_m[valid_mask], margin=0.2
                )

            if args.use_rsg and (epoch + 1 >= args.rsg_start_epoch):
                head_mask = (y_m == args.head_class)
                head_feats = feat.detach()[head_mask]
                if head_feats.numel() > 0:
                    model.head_center.copy_(
                        update_head_center_ema(head_feats, model.head_center, args.rsg_center_momentum)
                    )
                f_syn, y_syn = rsg_generate_syn_features(
                    feat, y_m, model.head_center,
                    head_class=args.head_class, tail_classes=(1, 2),
                    gamma=args.rsg_gamma, syn_per_tail=args.rsg_syn_per_tail,
                )
                if f_syn is not None:
                    logits_syn = model.mole_cls(model.zm_proj(f_syn))
                    loss = loss + args.rsg_lambda * criterion(logits_syn, y_syn)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            all_preds.extend(torch.argmax(y_m_hat, dim=1).detach().cpu().numpy())
            all_labels.extend(y_m.detach().cpu().numpy())

        train_b_acc = balanced_accuracy_score(all_labels, all_preds)

        model.eval()
        val_losses, val_preds, val_labels = [], [], []
        with torch.no_grad():
            for imgs, y_p, y_m in val_loader:
                imgs, y_p, y_m = imgs.to(device), y_p.to(device), y_m.to(device)
                _, _, y_m_hat = model(imgs, y_p)
                val_losses.append(criterion(y_m_hat, y_m).item())
                val_preds.extend(torch.argmax(y_m_hat, dim=1).cpu().numpy())
                val_labels.extend(y_m.cpu().numpy())

        val_b_acc = balanced_accuracy_score(val_labels, val_preds)

        history['train_loss'].append(float(np.mean(train_losses)))
        history['val_loss'].append(float(np.mean(val_losses)))
        history['train_b_acc'].append(train_b_acc)
        history['val_b_acc'].append(val_b_acc)

        print(f"  Epoch [{epoch+1}/{args.num_epochs}] "
              f"Loss {np.mean(train_losses):.4f} | Val Loss {np.mean(val_losses):.4f} | "
              f"B-Acc {train_b_acc:.4f} | Val B-Acc {val_b_acc:.4f}")

        if val_b_acc > best_val_b_acc:
            best_val_b_acc = val_b_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"    -> Best model saved (Val B-Acc: {val_b_acc:.4f})")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Evaluate best checkpoint on validation set
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    final_probs, final_preds, final_targets = [], [], []
    with torch.no_grad():
        for imgs, y_p, y_m in val_loader:
            imgs, y_p = imgs.to(device), y_p.to(device)
            _, _, y_m_hat = model(imgs, y_p)
            final_probs.extend(torch.softmax(y_m_hat, dim=1).cpu().numpy())
            final_preds.extend(torch.argmax(y_m_hat, dim=1).cpu().numpy())
            final_targets.extend(y_m.numpy())

    metrics, _ = calculate_metrics(final_targets, final_preds, np.array(final_probs), args.num_classes)
    plot_curves(history, fold, args.output_dir)
    return metrics


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    df = pd.read_csv(args.csv_path)
    valid_pids = {f.replace('.npz', '') for f in os.listdir(args.data_root) if f.endswith('.npz')}
    df = df[df['PatientID'].astype(str).isin(valid_pids)].reset_index(drop=True)
    df['MolSubtype'] = df['MolSubtype'].astype(int)
    print(f"Patients: {len(df)} | Classes: {df['MolSubtype'].value_counts().to_dict()}")

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    all_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['MolSubtype']), start=1):
        print(f"\n{'='*35} Fold {fold}/{args.n_folds} {'='*35}")
        metrics = train_one_fold(
            fold,
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
            args, device,
        )
        metrics['Fold'] = fold
        all_metrics.append(metrics)
        print(f"  Fold {fold} → B-Acc {metrics['Balanced_ACC']:.4f} | AUC {metrics['AUC']:.4f}")

    # Save results
    cols = ['Fold', 'Balanced_ACC', 'AUC', 'F1', 'MCC', 'ACC',
            'Sensitivity', 'Specificity', 'Recall_0', 'Recall_1', 'Recall_2']
    res_df = pd.DataFrame(all_metrics)[cols]
    mean_row = res_df.mean(numeric_only=True)
    mean_row['Fold'] = 'Mean'
    res_df = pd.concat([res_df, pd.DataFrame([mean_row])], ignore_index=True)
    res_df.to_excel(os.path.join(args.output_dir, 'results.xlsx'), index=False)

    b_accs = [m['Balanced_ACC'] for m in all_metrics]
    summary = {
        'backbone': args.backbone,
        'lambda_orth': args.lambda_orth,
        'lambda_cc': args.lambda_cc,
        'rsg_gamma': args.rsg_gamma,
        'rsg_lambda': args.rsg_lambda,
        'mean_balanced_acc': float(np.mean(b_accs)),
        'std_balanced_acc': float(np.std(b_accs)),
        'mean_auc': float(np.nanmean([m['AUC'] for m in all_metrics])),
        'mean_f1': float(np.mean([m['F1'] for m in all_metrics])),
        'per_fold': all_metrics,
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"Balanced ACC: {summary['mean_balanced_acc']:.4f} ± {summary['std_balanced_acc']:.4f}")
    print(f"AUC:          {summary['mean_auc']:.4f}")
    print(f"F1:           {summary['mean_f1']:.4f}")
    print(res_df.to_string(index=False))


if __name__ == '__main__':
    main()
