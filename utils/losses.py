import torch
import torch.nn.functional as F


def orthogonal_loss(z_p, z_m):
    """Penalise cosine alignment between pathology and molecular embeddings."""
    z_p = F.normalize(z_p, dim=1)
    z_m = F.normalize(z_m, dim=1)
    return torch.mean(torch.abs(torch.sum(z_p * z_m, dim=1)))


def pathology_conditional_contrastive_loss(z_m, y_p, y_m, margin=0.2):
    """
    Push apart same-grade, different-subtype (hard negative) pairs in molecular space.
    """
    z_m = F.normalize(z_m, dim=1)
    sim = torch.matmul(z_m, z_m.t())
    N = z_m.size(0)
    loss = 0.0
    count = 0
    for i in range(N):
        mask = (y_p == y_p[i]) & (y_m != y_m[i])
        mask[i] = False
        if mask.sum() == 0:
            continue
        loss = loss + F.relu(sim[i, mask] - margin).mean()
        count += 1
    if count == 0:
        return torch.tensor(0.0, device=z_m.device)
    return loss / count
