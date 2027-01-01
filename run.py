import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch

from lift.data import selective_request, whole_group_request
from lift.encoder import load_clip
from lift.evaluation import SelectiveEvaluator, WholeGroupEvaluator
from lift.trainer import LIFTConfig, unlearn


def parse_args():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--whole_group', choices=['stanford_dogs', 'cub', 'stanford_cars'])
    task.add_argument('--request', type=Path, help='selective request, e.g. requests/cars_audi.json')
    parser.add_argument('--data_root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--clip', default='ViT-B/16', help='CLIP model name or path to its weights')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    for field in fields(LIFTConfig):
        parser.add_argument(f'--{field.name}', type=field.type, default=field.default)
    return parser.parse_args()


def report(results):
    methods = {'Original CLIP': [results['original']], 'LIFT': list(results['lift'].values())}
    print('\n' + ' ' * 14 + ''.join(f'{metric:>14}' for metric in results['original']))
    for name, rows in methods.items():
        cells = []
        for metric in results['original']:
            values = torch.tensor([row[metric] for row in rows])
            cells.append(f'{values.mean():.2f}' + (f' ± {values.std(correction=0):.2f}' if len(rows) > 1 else ''))
        print(f'{name:14}' + ''.join(f'{cell:>14}' for cell in cells))


def main():
    args = parse_args()
    cfg = LIFTConfig(**{field.name: getattr(args, field.name) for field in fields(LIFTConfig)})
    model, preprocess = load_clip(args.clip, args.device)
    common = dict(device=args.device, workers=args.workers)
    if args.whole_group:
        name = args.whole_group
        request = whole_group_request(args.data_root, name)
        evaluate = WholeGroupEvaluator(model, preprocess, args.data_root, name, **common)
    else:
        name, spec = args.request.stem, json.loads(args.request.read_text())
        request = selective_request(args.data_root, spec['dataset'], spec['forget'])
        evaluate = SelectiveEvaluator(model, preprocess, args.data_root, spec['dataset'], spec['forget'], **common)

    output = args.output or Path('outputs') / name
    results = {'original': evaluate(model.visual, args.seeds), 'lift': {}}
    for seed, visual in unlearn(model, preprocess, request, cfg, args.clip, args.seeds, output, args.device):
        results['lift'][seed] = evaluate(visual, [seed])
        print(f'seed {seed}: ' + '  '.join(f'{k} {v:.2f}' for k, v in results['lift'][seed].items()), flush=True)
    (output / 'results.json').write_text(json.dumps(results, indent=2))
    report(results)


if __name__ == '__main__':
    main()
