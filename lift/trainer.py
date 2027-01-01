from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapter import LIFTAdapter, retain_inactive_bases
from .anchors import cluster_anchors
from .encoder import encode_classes, encode_images, load_clip
from .losses import class_transport_loss, forget_text_loss, retain_distillation_loss


@dataclass
class LIFTConfig:
    steps: int = 800
    batch_size: int = 128
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup: int = 50
    grad_clip: float = 5.0
    lambda_text: float = 1.0
    lambda_retain: float = 3.0
    tau_text: float = 0.05
    tau_kd: float = 2.0
    clusters: int = 16
    anchors_per_cluster: int = 256
    subspace_dim: int = 64
    ridge: float = 1e-3
    rank: int = 16
    alpha: float = 16.0


@dataclass
class TrainingData:
    forget_tokens: torch.Tensor
    forget_labels: torch.Tensor
    forget_clusters: torch.Tensor
    forget_text: torch.Tensor
    retain_tokens: torch.Tensor
    retain_features: torch.Tensor
    retain_text: torch.Tensor
    anchor_features: torch.Tensor
    cluster_anchors: torch.Tensor
    bases: dict
    logit_scale: float


def prepare(model, preprocess, request, cfg, device):
    visual = model.visual
    labels = torch.tensor([s.label for s in request.forget])
    forget, forget_tokens = encode_images(visual, request.forget, preprocess, device, tokens=True)
    retain, retain_tokens = encode_images(visual, request.retain, preprocess, device, tokens=True)
    if request.basis_from_anchors:
        anchors, basis_tokens = encode_images(visual, request.anchors, preprocess, device, tokens=True)
    else:
        anchors, basis_tokens = encode_images(visual, request.anchors, preprocess, device), retain_tokens
    clusters, nearest = cluster_anchors(
        F.normalize(forget, dim=-1), labels, F.normalize(retain, dim=-1), F.normalize(anchors, dim=-1),
        cfg.clusters, cfg.anchors_per_cluster, cfg.subspace_dim, cfg.ridge)
    return TrainingData(
        forget_tokens=forget_tokens,
        forget_labels=labels,
        forget_clusters=clusters,
        forget_text=encode_classes(model, request.forget_names, request.forget_prompt, device),
        retain_tokens=retain_tokens,
        retain_features=retain,
        retain_text=encode_classes(model, request.retain_names, request.retain_prompt, device),
        anchor_features=anchors,
        cluster_anchors=nearest,
        bases=retain_inactive_bases(visual, forget_tokens, basis_tokens, cfg.rank, cfg.ridge, device),
        logit_scale=model.logit_scale.exp().item(),
    )


def sample_forget(groups, n, generator):
    size, extra = divmod(n, len(groups))
    return torch.cat([g[torch.randint(len(g), (size + (i < extra),), generator=generator, device=g.device)]
                      for i, g in enumerate(groups)])


def sample_anchors(clusters, nearest, generator):
    pool = nearest.shape[1]
    picks = [torch.randint(pool, (1,), generator=generator, device=nearest.device) for _ in range(len(clusters))]
    return nearest[clusters, torch.cat(picks)]


def train(adapter, data, cfg, seed, device):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    forget_tokens, retain_tokens = data.forget_tokens.to(device), data.retain_tokens.to(device)
    labels, clusters = data.forget_labels.to(device), data.forget_clusters.to(device)
    forget_text = F.normalize(data.forget_text.to(device), dim=-1)
    retain_text = F.normalize(data.retain_text.to(device), dim=-1)
    retain_features = F.normalize(data.retain_features.to(device), dim=-1)
    anchor_features = F.normalize(data.anchor_features.to(device), dim=-1)
    nearest = data.cluster_anchors.to(device)
    groups = [(clusters == s).nonzero(as_tuple=True)[0] for s in range(cfg.clusters)]
    groups = [g for g in groups if len(g) >= 2]

    parameters = adapter.trainable()
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / cfg.warmup))
    for step in range(1, cfg.steps + 1):
        idx = sample_forget(groups, cfg.batch_size, generator)
        anchors = anchor_features[sample_anchors(clusters[idx], nearest, generator)]
        z = F.normalize(adapter(forget_tokens[idx]), dim=-1)
        transport = class_transport_loss(z, labels[idx], clusters[idx], anchors)
        text = forget_text_loss(z, forget_text[labels[idx]], cfg.tau_text)

        size = min(cfg.batch_size, len(retain_tokens))
        idx = torch.randint(len(retain_tokens), (size,), generator=generator, device=device)
        z = F.normalize(adapter(retain_tokens[idx]), dim=-1)
        retain = retain_distillation_loss(z, retain_features[idx], retain_text, data.logit_scale, cfg.tau_kd)

        loss = transport + cfg.lambda_retain * retain + cfg.lambda_text * text
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0:
            print(f'step {step}/{cfg.steps}  loss {loss.item():.4f}  transport {transport.item():.4f}  '
                  f'text {text.item():.4f}  retain {retain.item():.4f}', flush=True)


def unlearn(model, preprocess, request, cfg, clip_name, seeds, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = None
    for seed in seeds:
        path = output / f'seed{seed}.pt'
        visual = load_clip(clip_name, device)[0].visual
        adapter = LIFTAdapter(visual, cfg.rank, cfg.alpha).to(device)
        if path.exists():
            checkpoint = torch.load(path, map_location='cpu')
            if checkpoint['config'] != asdict(cfg):
                raise ValueError(f'{path} was trained with a different config')
            adapter.load_state_dict(checkpoint['adapter'], strict=False)
            print(f'loaded {path}', flush=True)
        else:
            if data is None:
                data = prepare(model, preprocess, request, cfg, device)
            adapter.load_state_dict(data.bases, strict=False)
            print(f'training seed {seed}', flush=True)
            train(adapter, data, cfg, seed, device)
            torch.save({'adapter': adapter.adapter_state(), 'config': asdict(cfg)}, path)
        adapter.merge()
        yield seed, visual
