import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch

SPLIT_DIR = Path(__file__).resolve().parents[1] / 'splits'


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    name: str


@dataclass(frozen=True)
class DatasetSpec:
    folder: str
    images: str
    split: str
    prompt: str
    overlap: tuple = ()  # Caltech-101 classes kept out of the anchor pool


@dataclass
class Request:
    forget: list
    forget_names: list
    forget_prompt: str
    retain: list
    retain_names: list
    retain_prompt: str
    anchors: list
    basis_from_anchors: bool


DATASETS = {
    'caltech101': DatasetSpec('caltech-101', '101_ObjectCategories', 'split_zhou_Caltech101.json', 'a photo of a {}.'),
    'stanford_dogs': DatasetSpec('stanford_dogs', 'Images', 'split_alexey_stanford_dogs.json', 'a photo of a {}.',
                                 ('dalmatian',)),
    'cub': DatasetSpec('cub', 'images', 'split_alexey_cub.json', 'a photo of a {}.',
                       ('emu', 'flamingo', 'flamingo_head', 'ibis', 'pigeon', 'rooster')),
    'stanford_cars': DatasetSpec('stanford_cars', '.', 'split_zhou_StanfordCars.json', 'a photo of a {}.',
                                 ('car_side',)),
    'food101': DatasetSpec('food-101', 'images', 'split_zhou_Food101.json', 'a photo of {}, a type of food.',
                           ('pizza',)),
    'resisc45': DatasetSpec('resisc45', 'images', 'split_resisc45.json', 'satellite imagery of {}.',
                            ('airplane', 'ferry', 'ketch', 'schooner')),
    'eurosat': DatasetSpec('eurosat', '2750', 'split_zhou_EuroSAT.json', 'a centered satellite photo of {}.'),
    'dtd': DatasetSpec('dtd', 'images', 'split_zhou_DescribableTextures.json', '{} texture.'),
    'domainnet_real': DatasetSpec('domainnet', '.', 'split_domainnet_real.json', 'a photo of a {}.'),
    'coco_crops': DatasetSpec('coco_crops', 'crops', 'split_coco_crops.json', 'a photo of a {}.'),
    'oxford_flowers': DatasetSpec('oxford_flowers', 'jpg', 'split_zhou_OxfordFlowers.json',
                                  'a photo of a {}, a type of flower.'),
    'fgvc_aircraft': DatasetSpec('fgvc_aircraft', 'images', '', 'a photo of a {}, a type of aircraft.'),
    'ucf101': DatasetSpec('ucf101', 'UCF-101-midframes', 'split_zhou_UCF101.json', 'a photo of a person doing {}.'),
}
OOD_DATASETS = ('oxford_flowers', 'fgvc_aircraft', 'ucf101')


def load_aircraft(root):
    names = (root / 'variants.txt').read_text().splitlines()
    labels = {name.strip(): i for i, name in enumerate(names)}
    splits = {}
    for split in ('train', 'val', 'test'):
        rows = [line.split(' ', 1) for line in (root / f'images_variant_{split}.txt').read_text().splitlines()]
        splits[split] = [Sample(root / 'images' / f'{image}.jpg', labels[name], name) for image, name in rows]
    return splits


def load_splits(data_root, dataset):
    spec = DATASETS[dataset]
    root = Path(data_root) / spec.folder
    if dataset == 'fgvc_aircraft':
        return load_aircraft(root)
    path = root / spec.split
    if not path.exists():
        path = SPLIT_DIR / spec.split
    rows = json.loads(path.read_text())
    return {split: [Sample(root / spec.images / image, label, name) for image, label, name in rows[split]]
            for split in ('train', 'val', 'test')}


def class_names(splits):
    names = {s.label: s.name for split in ('train', 'val', 'test') for s in splits[split]}
    return dict(sorted(names.items()))


def split_classes(names, forget_names):
    missing = set(forget_names) - set(names.values())
    if missing:
        raise ValueError(f'unknown classes: {sorted(missing)}')
    forget = {label: name for label, name in names.items() if name in set(forget_names)}
    return forget, {label: name for label, name in names.items() if label not in forget}


def relabel(samples, labels):
    index = {label: i for i, label in enumerate(labels)}
    return [Sample(s.path, index[s.label], s.name) for s in samples if s.label in index]


def subsample(samples, n, seed=0):
    if len(samples) <= n:
        return list(samples)
    order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(seed))[:n]
    return [samples[i] for i in order.tolist()]


def cap_class(samples, label, n, seed=2026):
    samples = sorted((s for s in samples if s.label == label), key=lambda s: str(s.path))
    if len(samples) <= n:
        return samples
    picked = random.Random(seed * 100003 + label).sample(samples, n)
    return sorted(picked, key=lambda s: str(s.path))


def anchor_pool(samples, overlap):
    normalize = lambda name: name.lower().replace(' ', '_').replace('-', '_')
    dropped = {normalize(name) for name in overlap}
    return [s for s in samples if normalize(s.name) not in dropped]


def whole_group_request(data_root, dataset, retain_size=256):
    spec, generic = DATASETS[dataset], load_splits(data_root, 'caltech101')
    splits = load_splits(data_root, dataset)
    names = class_names(splits)
    return Request(
        forget=relabel(splits['train'], list(names)),
        forget_names=list(names.values()),
        forget_prompt=spec.prompt,
        retain=subsample(generic['train'], retain_size),
        retain_names=list(class_names(generic).values()),
        retain_prompt=DATASETS['caltech101'].prompt,
        anchors=anchor_pool(generic['train'], spec.overlap),
        basis_from_anchors=True,
    )


def selective_request(data_root, dataset, forget_names, retain_size=2048, per_class=50):
    spec, generic = DATASETS[dataset], load_splits(data_root, 'caltech101')
    splits = load_splits(data_root, dataset)
    forget, siblings = split_classes(class_names(splits), forget_names)
    sibling_images = [s for label in siblings for s in cap_class(splits['train'], label, per_class)]
    return Request(
        forget=relabel(splits['train'], list(forget)),
        forget_names=list(forget.values()),
        forget_prompt=spec.prompt,
        retain=subsample(generic['train'] + sibling_images, retain_size),
        retain_names=[*class_names(generic).values(), *siblings.values()],
        retain_prompt=DATASETS['caltech101'].prompt,
        anchors=anchor_pool(generic['train'], (*spec.overlap, *forget_names)),
        basis_from_anchors=False,
    )
