import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from sklearn.cluster import KMeans


def forget_subspace(forget, labels, retain, dim, ridge):
    classes, width = int(labels.max()) + 1, forget.shape[1]
    sums = torch.zeros(classes, width).index_add_(0, labels, forget)
    prototypes = F.normalize(sums / labels.bincount().unsqueeze(-1), dim=-1)

    order = torch.randperm(len(retain), generator=torch.Generator().manual_seed(0))[:256]
    basis = torch.linalg.qr((retain[order] if len(retain) > 256 else retain).T)[0]
    residual = prototypes - (prototypes @ basis) @ basis.T
    residual = residual / residual.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    forget_cov = residual.T @ residual

    centered = retain - retain.mean(dim=0, keepdim=True)
    retain_cov = centered.T @ centered / (len(retain) - 1)
    retain_cov = 0.5 * (retain_cov + retain_cov.T) + ridge * torch.eye(width)

    f, r = forget_cov.double().numpy(), retain_cov.double().numpy()
    values, vectors = eigh(0.5 * (f + f.T), 0.5 * (r + r.T))
    u = torch.from_numpy(vectors[:, np.argsort(-values)[:dim]]).float()
    return u / u.norm(dim=0, keepdim=True).clamp(min=1e-8)


def cluster_anchors(forget, labels, retain, anchors, clusters, per_cluster, subspace_dim, ridge):
    if subspace_dim:
        u = forget_subspace(forget, labels, retain, subspace_dim, ridge)
        forget, anchors = forget - (forget @ u) @ u.T, anchors - (anchors @ u) @ u.T
    kmeans = KMeans(n_clusters=clusters, n_init=10, random_state=0).fit(forget.double().numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).float()
    distance = ((centers ** 2).sum(-1, keepdim=True) + (anchors ** 2).sum(-1, keepdim=True).T
                - 2.0 * (centers @ anchors.T))
    nearest = distance.topk(min(per_cluster, len(anchors)), dim=-1, largest=False).indices
    return torch.from_numpy(kmeans.labels_).long(), nearest
