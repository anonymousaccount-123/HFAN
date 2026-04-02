import torch
import torch.nn as nn
import torch.nn.functional as F


class HFAN(nn.Module):
    """
    Hierarchical Feature Augmentation Network (HFAN).

    Modules:
      - Encoder:           shared 2D backbone with batch-folding (from backbone factory)
      - Molecular head:    linear projection + classifier
      - Pathology branch:  embedding table for binary grade label
      - head_center:       EMA buffer of the majority-class centroid (used by RSG)
    """

    def __init__(self, encoder, encoder_feat_dim, z_dim=256,
                 num_patho_classes=2, num_molecular=3):
        super().__init__()
        self.encoder = encoder
        self.zm_proj = nn.Linear(encoder_feat_dim, z_dim)
        self.mole_cls = nn.Linear(z_dim, num_molecular)
        self.patho_embedding = nn.Embedding(num_patho_classes, z_dim)
        self.register_buffer('head_center', torch.zeros(encoder_feat_dim))

    def forward(self, x, y_p_label, return_feat512=False):
        feat = self.encoder(x)
        z_m = self.zm_proj(feat)
        y_m_hat = self.mole_cls(z_m)

        z_p = torch.zeros_like(z_m)
        valid_mask = (y_p_label >= 0)
        if valid_mask.any():
            z_p[valid_mask] = self.patho_embedding(y_p_label[valid_mask])

        if return_feat512:
            return feat, z_p, z_m, y_m_hat
        return z_p, z_m, y_m_hat
