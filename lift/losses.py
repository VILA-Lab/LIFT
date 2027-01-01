import torch
import torch.nn.functional as F

KERNEL_SCALES = (0.05, 0.1, 0.2, 0.5, 1.0)


def rbf_mixture(x, y):
    distance = (x ** 2).sum(-1, keepdim=True) + (y ** 2).sum(-1, keepdim=True).T - 2.0 * (x @ y.T)
    distance = distance.clamp(min=0.0)
    return sum(torch.exp(-1.0 / (2.0 * scale ** 2) * distance) for scale in KERNEL_SCALES)


def mmd(x, y):
    return rbf_mixture(x, x).mean() + rbf_mixture(y, y).mean() - 2.0 * rbf_mixture(x, y).mean()


def class_transport_loss(features, labels, clusters, anchors):
    losses = []
    for s in clusters.unique():
        in_cluster = clusters == s
        for c in labels[in_cluster].unique():
            group = in_cluster & (labels == c)
            if group.sum() >= 2:
                losses.append(mmd(features[group], anchors[in_cluster]))
    return torch.stack(losses).mean() if losses else features.new_zeros(())


def forget_text_loss(features, class_text, tau):
    return ((features * class_text).sum(-1) - tau).clamp(min=0.0).mean()


def retain_distillation_loss(features, original, text, logit_scale, tau):
    student = F.log_softmax(logit_scale * (features @ text.T) / tau, dim=-1)
    teacher = F.softmax(logit_scale * (original @ text.T) / tau, dim=-1)
    return tau ** 2 * F.kl_div(student, teacher, reduction='batchmean')
