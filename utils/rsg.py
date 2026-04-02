import torch


@torch.no_grad()
def update_head_center_ema(head_feats, center_ema, momentum=0.9):
    """Update the majority-class centroid via exponential moving average."""
    if head_feats is None or head_feats.numel() == 0:
        return center_ema
    mu = head_feats.mean(dim=0)
    return momentum * center_ema + (1 - momentum) * mu


def rsg_generate_syn_features(feats, labels, head_center, head_class=0,
                               tail_classes=(1, 2), gamma=1.0, syn_per_tail=1):
    """
    Generate synthetic minority-class features by transferring majority residuals.

    For each tail-class sample h_k, synthesises:
        h_k + gamma * r_{j*}   where  r_{j*} = h_{j*} - mu
    """
    device = feats.device
    head_mask = (labels == head_class)
    tail_mask = torch.zeros_like(labels, dtype=torch.bool)
    for c in tail_classes:
        tail_mask |= (labels == c)

    head_feats = feats[head_mask]
    tail_feats = feats[tail_mask]
    tail_labels = labels[tail_mask]

    if head_feats.shape[0] < 2 or tail_feats.shape[0] < 1:
        return None, None

    residuals = head_feats - head_center.unsqueeze(0)
    n_tail = tail_feats.shape[0]
    n_syn = n_tail * syn_per_tail

    idx_r = torch.randint(0, residuals.shape[0], (n_syn,), device=device)
    idx_t = torch.randint(0, n_tail, (n_syn,), device=device)

    f_syn = tail_feats[idx_t] + gamma * residuals[idx_r]
    y_syn = tail_labels[idx_t]
    return f_syn, y_syn
