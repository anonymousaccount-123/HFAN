import random
import torch
import torchvision.transforms.functional as TF


def augment_batch(imgs):
    """Apply random flips and rotation to each sample in a batch."""
    out = []
    for x in imgs:
        if random.random() > 0.5:
            x = TF.hflip(x)
        if random.random() > 0.5:
            x = TF.vflip(x)
        if random.random() > 0.5:
            x = TF.rotate(x, random.uniform(-15, 15))
        out.append(x)
    return torch.stack(out, dim=0)
