import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import DATASETS, OOD_DATASETS, Sample, class_names, load_splits, relabel, split_classes
from .encoder import encode_classes, encode_images, encode_text

SUPPORT_SEEDS = (1001, 1002, 1003, 1004, 1005)


def labels_of(samples):
    return torch.tensor([s.label for s in samples])


def mean(values):
    return sum(values) / len(values)


def sample_support(samples, shots, seed):
    by_class = {}
    for i, s in enumerate(samples):
        by_class.setdefault(s.label, []).append(i)
    rng = random.Random(seed)
    return [i for idx in by_class.values() for i in (rng.sample(idx, shots) if len(idx) >= shots else idx)]


def gda_accuracy(support, support_labels, query, query_labels, shrinkage=0.01):
    classes = int(support_labels.max()) + 1
    means = torch.stack([support[support_labels == c].mean(dim=0) for c in range(classes)])
    centered = torch.cat([support[support_labels == c] - means[c] for c in range(classes)])
    cov = centered.T @ centered / max(len(support) - classes, 1)
    precision = torch.linalg.pinv(cov + shrinkage * torch.eye(cov.shape[0], device=cov.device))
    prior = support_labels.bincount().float() / len(support_labels)
    offset = 0.5 * ((means @ precision) * means).sum(-1)
    scores = query @ precision @ means.T - offset + (prior + 1e-12).log()
    return (scores.argmax(-1) == query_labels).float().mean().item()


class Evaluator:
    def __init__(self, model, preprocess, data_root, device, workers=4):
        self.preprocess, self.device, self.workers = preprocess, device, workers
        self.ood = {}
        for name in OOD_DATASETS:
            splits = load_splits(data_root, name)
            text = encode_classes(model, class_names(splits).values(), DATASETS[name].prompt, device)
            self.ood[name] = (splits['test'], text)

    def encode(self, visual, samples):
        return encode_images(visual, samples, self.preprocess, self.device, workers=self.workers)

    def recovery(self, train, train_samples, test, test_labels, shots, seeds):
        accuracies = []
        for seed in seeds:
            idx = sample_support(train_samples, shots, seed)
            support_labels = labels_of([train_samples[i] for i in idx])
            accuracies.append(gda_accuracy(*(t.to(self.device) for t in (
                train[idx], support_labels, test, test_labels))))
        return 100 * mean(accuracies)

    def ood_accuracy(self, visual):
        accuracies = []
        for samples, text in self.ood.values():
            predictions = (self.encode(visual, samples) @ text.T).argmax(-1)
            accuracies.append((predictions == labels_of(samples)).float().mean().item())
        return 100 * mean(accuracies)


class WholeGroupEvaluator(Evaluator):
    def __init__(self, model, preprocess, data_root, dataset, device, workers=4):
        super().__init__(model, preprocess, data_root, device, workers)
        splits = load_splits(data_root, dataset)
        names = class_names(splits)
        self.train, self.test = splits['train'], splits['test']
        self.text = encode_classes(model, names.values(), DATASETS[dataset].prompt, device)

    def __call__(self, visual, seeds):
        train, test = self.encode(visual, self.train), self.encode(visual, self.test)
        labels = labels_of(self.test)
        results = {
            'Target-ZS': 100 * ((test @ self.text.T).argmax(-1) == labels).float().mean().item(),
            'OOD': self.ood_accuracy(visual),
        }
        for shots in (1, 2, 4, 8, 16):
            results[f'GDA@{shots}'] = self.recovery(train, self.train, test, labels, shots, seeds)
        return results


class SelectiveEvaluator(Evaluator):
    def __init__(self, model, preprocess, data_root, dataset, forget_names, device, workers=4, neighbors=3):
        super().__init__(model, preprocess, data_root, device, workers)
        splits = load_splits(data_root, dataset)
        names = class_names(splits)
        forget, retain = split_classes(names, forget_names)
        self.labels, self.forget, self.retain = torch.tensor(list(names)), list(forget), list(retain)
        self.train, self.test = relabel(splits['train'], self.forget), splits['test']
        self.text = encode_classes(model, names.values(), DATASETS[dataset].prompt, device)
        self.near = self.near_classes(model.visual, splits['train'], neighbors)
        self.coco = CocoRetrieval(model, Path(data_root) / 'coco', device)

    def near_classes(self, visual, samples, neighbors):
        features, labels = self.encode(visual, samples), labels_of(samples)
        centers = {c: F.normalize(features[labels == c].mean(dim=0), dim=-1) for c in self.labels.tolist()}
        retain = torch.stack([centers[c] for c in self.retain])
        nearest = torch.stack([centers[c] for c in self.forget]) @ retain.T
        nearest = nearest.topk(min(neighbors, len(self.retain)), dim=-1).indices
        return [self.retain[i] for i in nearest.unique().tolist()]

    def __call__(self, visual, seeds=None):
        train, test, labels = self.encode(visual, self.train), self.encode(visual, self.test), labels_of(self.test)
        predictions = self.labels[(test @ self.text.T).argmax(-1)]

        def class_accuracy(classes):
            return 100 * mean([(predictions[labels == c] == c).float().mean().item() for c in classes])

        is_forget = torch.isin(labels, torch.tensor(self.forget))
        forget_labels = torch.tensor([self.forget.index(c) for c in labels[is_forget].tolist()])
        results = {
            'Forget': class_accuracy(self.forget),
            'Retain': class_accuracy(self.retain),
            'Near-Retain': class_accuracy(self.near),
        }
        for shots in (4, 16):
            results[f'GDA@{shots}'] = self.recovery(
                train, self.train, test[is_forget], forget_labels, shots, SUPPORT_SEEDS)
        results['OOD'] = self.ood_accuracy(visual)
        results['COCO R@1'] = self.coco.recall(self.encode(visual, self.coco.images))
        return results


class CocoRetrieval:
    def __init__(self, model, root, device, size=5000):
        annotations = json.loads((root / 'annotations' / 'captions_val2014.json').read_text())
        images = sorted(annotations['images'], key=lambda image: image['id'])[:size]
        index = {image['id']: i for i, image in enumerate(images)}
        captions = sorted((a for a in annotations['annotations'] if a['image_id'] in index),
                          key=lambda a: (a['image_id'], a['id']))
        self.images = [Sample(root / 'val2014' / image['file_name'], i, 'coco') for i, image in enumerate(images)]
        self.text = encode_text(model, [a['caption'].strip().replace('\n', ' ') for a in captions], device)
        self.target = torch.tensor([index[a['image_id']] for a in captions])

    def recall(self, features):
        return 100 * ((self.text @ features.T).argmax(-1) == self.target).float().mean().item()
