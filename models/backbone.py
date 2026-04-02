"""
Backbone factory for DCE-MRI experiments.

All backbones use batch-folding: each of the 10 DCE timepoint channels is
processed independently as a pseudo-RGB image, then patient-level features
are obtained by mean-pooling across timepoints.

  Input:  x  [B, 10, 224, 224]
  Output: feat [B, feat_dim]

Supported backbones:
  resnet18_imagenet     — ResNet18 pretrained on ImageNet (original baseline)
  resnet50_radimagenet  — ResNet50 pretrained on RadImageNet (radiology domain)
  dinov2_vits14         — DINOv2 ViT-S/14 (strong generalist vision foundation model)

Usage:
  from experiments.backbone import get_backbone
  backbone = get_backbone('resnet50_radimagenet', radimagenet_weights='path/to/weights.pth')
  feat = backbone(x)   # [B, backbone.feat_dim]

RadImageNet weights:
  Download from: https://github.com/BMEII-AI/RadImageNet
  File: RadImageNet-ResNet50_notop_torch.pth
  Pass its path via radimagenet_weights= or --radimagenet_weights CLI arg.
"""

import os
import torch
import torch.nn as nn
from torchvision import models

# Default local cache path for DINOv2 weights (downloaded manually when hub is blocked)
_DINOV2_CACHE = os.path.expanduser('~/.cache/torch/hub/checkpoints')


def _load_dinov2_timm(timm_model_name: str, feat_dim: int, label: str) -> 'Backbone2D':
    """Load DINOv2 via timm from local weights, falling back to timm pretrained download."""
    try:
        import timm
    except ImportError:
        raise RuntimeError("timm not installed. Run: pip install timm")

    model = timm.create_model(timm_model_name, pretrained=False, num_classes=0, dynamic_img_size=True)

    # Map timm model name to expected local weights filename
    _timm_to_filename = {
        'vit_small_patch14_dinov2': 'dinov2_vits14_pretrain.pth',
        'vit_base_patch14_dinov2':  'dinov2_vitb14_pretrain.pth',
    }
    local_candidates = [
        os.path.join(_DINOV2_CACHE, _timm_to_filename.get(timm_model_name, f'{timm_model_name}_pretrain.pth')),
    ]
    loaded = False
    for path in local_candidates:
        if os.path.exists(path):
            state = torch.load(path, map_location='cpu')
            missing, unexpected = model.load_state_dict(state, strict=False)
            non_trivial_missing = [k for k in missing if 'head' not in k]
            if non_trivial_missing:
                print(f"[backbone] WARNING: {len(non_trivial_missing)} non-head keys missing")
            print(f"[backbone] {label} loaded from local: {path}")
            loaded = True
            break

    if not loaded:
        # Fall back to timm's pretrained download
        print(f"[backbone] Local weights not found, trying timm pretrained download...")
        model = timm.create_model(timm_model_name, pretrained=True, num_classes=0, dynamic_img_size=True)

    for p in model.parameters():
        p.requires_grad_(False)

    encoder = _DINOv2Encoder(model)
    print(f"[backbone] {label} (frozen) — feat_dim={feat_dim}")
    return Backbone2D(encoder, feat_dim=feat_dim, use_temporal_attn=False)  # attn not used for frozen DINOv2


# ---------------------------------------------------------------------------
# Internal encoder wrappers
# ---------------------------------------------------------------------------

class _ResNetEncoder(nn.Module):
    """Strips the final FC from a ResNet and adds Flatten. Output: [B, feat_dim]."""
    def __init__(self, resnet):
        super().__init__()
        self.body = nn.Sequential(*list(resnet.children())[:-1])  # drops avgpool's squeeze too? No — avgpool stays
        # resnet.children()[-1] is the fc layer; avgpool is second-to-last child
        # Output of body: [B, C, 1, 1] → need flatten
        self.flatten = nn.Flatten()

    def forward(self, x):
        return self.flatten(self.body(x))   # [B, feat_dim]


class _DINOv2Encoder(nn.Module):
    """Wraps DINOv2 to return the CLS token as a flat feature vector."""
    def __init__(self, dino_model):
        super().__init__()
        self.model = dino_model

    def forward(self, x):
        return self.model(x)   # [B, embed_dim] — DINOv2 forward() returns CLS token


# ---------------------------------------------------------------------------
# Batch-folding wrapper (shared by all 2D backbones)
# ---------------------------------------------------------------------------

class Backbone2D(nn.Module):
    """
    Applies a 2D encoder to each DCE timepoint independently (batch-folding),
    then pools across timepoints to get a patient-level feature vector.

    encoder:  nn.Module with forward(x: [B, 3, H, W]) -> [B, feat_dim]
    feat_dim: int, output feature dimension
    use_temporal_attn: if True, use learned attention over N timepoints instead of mean pooling
    """
    def __init__(self, encoder: nn.Module, feat_dim: int, use_temporal_attn: bool = False):
        super().__init__()
        self.encoder = encoder
        self.feat_dim = feat_dim
        self.use_temporal_attn = use_temporal_attn
        if use_temporal_attn:
            # Small 2-layer MLP to produce a scalar attention score per timepoint
            self.attn_net = nn.Sequential(
                nn.Linear(feat_dim, feat_dim // 4),
                nn.Tanh(),
                nn.Linear(feat_dim // 4, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, H, W]  (N=10 DCE timepoints)
        B, N, H, W = x.shape

        # Replicate single-channel to 3-channel (pseudo-RGB)
        x = x.unsqueeze(2).repeat(1, 1, 3, 1, 1)   # [B, N, 3, H, W]
        x = x.view(B * N, 3, H, W)                  # [B*N, 3, H, W]

        feat = self.encoder(x)                       # [B*N, feat_dim]
        feat = feat.view(B, N, self.feat_dim)        # [B, N, feat_dim]

        if self.use_temporal_attn:
            attn = self.attn_net(feat)               # [B, N, 1]
            attn = torch.softmax(attn, dim=1)        # normalise over N timepoints
            feat = (attn * feat).sum(dim=1)          # [B, feat_dim]  — attended pooling
        else:
            feat = feat.mean(dim=1)                  # [B, feat_dim]  — mean pooling over timepoints
        return feat


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_backbone(name: str, radimagenet_weights: str = None,
                 use_temporal_attn: bool = False) -> Backbone2D:
    """
    Returns a Backbone2D instance ready for use in experiments.

    Args:
        name: one of 'resnet18_imagenet', 'resnet50_radimagenet', 'dinov2_vits14'
        radimagenet_weights: path to RadImageNet-ResNet50_notop_torch.pth
                             (required when name='resnet50_radimagenet')
        use_temporal_attn: if True, use learned attention pooling over DCE timepoints

    Returns:
        Backbone2D with .feat_dim attribute set correctly.
    """
    name = name.lower().strip()

    # ------------------------------------------------------------------
    if name == 'resnet18_imagenet':
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        encoder = _ResNetEncoder(base)
        print(f"[backbone] ResNet18 (ImageNet) — feat_dim=512")
        return Backbone2D(encoder, feat_dim=512, use_temporal_attn=use_temporal_attn)

    # ------------------------------------------------------------------
    elif name == 'resnet50_radimagenet':
        base = models.resnet50(weights=None)

        if radimagenet_weights is None:
            # Try common default locations
            candidates = [
                os.path.join(os.path.dirname(__file__), '..', 'weights', 'RadImageNet-ResNet50_notop_torch.pth'),
                os.path.expanduser('~/weights/RadImageNet-ResNet50_notop_torch.pth'),
                'RadImageNet-ResNet50_notop_torch.pth',
            ]
            for c in candidates:
                if os.path.exists(c):
                    radimagenet_weights = os.path.abspath(c)
                    break

        if radimagenet_weights is None or not os.path.exists(radimagenet_weights):
            raise FileNotFoundError(
                "RadImageNet weights not found.\n"
                "Download from: https://github.com/BMEII-AI/RadImageNet\n"
                "File: RadImageNet-ResNet50_notop_torch.pth\n"
                "Then pass: --radimagenet_weights /path/to/RadImageNet-ResNet50_notop_torch.pth\n"
                "Or place at: experiments/../weights/RadImageNet-ResNet50_notop_torch.pth"
            )

        state_dict = torch.load(radimagenet_weights, map_location='cpu')
        # Handle weights that use 'backbone.N.*' keys (e.g., RadImageNet .pt format)
        # Remap numeric backbone indices to torchvision ResNet50 named keys
        _idx_to_name = {
            '0': 'conv1', '1': 'bn1', '2': 'relu', '3': 'maxpool',
            '4': 'layer1', '5': 'layer2', '6': 'layer3', '7': 'layer4',
            '8': 'avgpool', '9': 'fc',
        }
        if any(k.startswith('backbone.') for k in state_dict):
            remapped = {}
            for k, v in state_dict.items():
                if k.startswith('backbone.'):
                    rest = k[len('backbone.'):]          # e.g. '4.0.conv1.weight'
                    idx = rest.split('.')[0]
                    suffix = rest[len(idx):]             # e.g. '.0.conv1.weight'
                    name = _idx_to_name.get(idx, idx)
                    remapped[name + suffix] = v
            state_dict = remapped
        # The 'notop' weights omit the final fc layer; load with strict=False
        missing, unexpected = base.load_state_dict(state_dict, strict=False)
        # Only the fc layer should be missing/unexpected
        non_fc_missing = [k for k in missing if 'fc' not in k]
        if non_fc_missing:
            print(f"[backbone] WARNING: unexpected missing keys: {non_fc_missing[:5]}")
        print(f"[backbone] ResNet50 (RadImageNet) loaded from {radimagenet_weights} — feat_dim=2048")
        encoder = _ResNetEncoder(base)
        return Backbone2D(encoder, feat_dim=2048, use_temporal_attn=use_temporal_attn)

    # ------------------------------------------------------------------
    elif name == 'dinov2_vits14':
        return _load_dinov2_timm('vit_small_patch14_dinov2', feat_dim=384, label='DINOv2 ViT-S/14')

    # ------------------------------------------------------------------
    elif name == 'dinov2_vitb14':
        return _load_dinov2_timm('vit_base_patch14_dinov2', feat_dim=768, label='DINOv2 ViT-B/14')

    # ------------------------------------------------------------------
    else:
        raise ValueError(
            f"Unknown backbone: '{name}'. "
            "Choose from: resnet18_imagenet, resnet50_radimagenet, dinov2_vits14, dinov2_vitb14"
        )
