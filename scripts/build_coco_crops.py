import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SPLIT = Path(__file__).resolve().parents[1] / 'splits' / 'split_coco_crops.json'


def crop(job):
    source, target, (x, y, w, h) = job
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    side, cx, cy = 1.10 * max(w, h), x + w / 2, y + h / 2
    with Image.open(source) as image:
        box = (max(0, cx - side / 2), max(0, cy - side / 2),
               min(image.width, cx + side / 2), min(image.height, cy + side / 2))
        image.convert('RGB').crop(tuple(map(int, box))).save(target, 'JPEG', quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=Path, default=Path('data'))
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    split, jobs = json.loads(SPLIT.read_text()), []
    for year, parts in (('train2014', ('train', 'val')), ('val2014', ('test',))):
        path = args.data_root / 'coco' / 'annotations' / f'instances_{year}.json'
        boxes = {a['id']: a['bbox'] for a in json.loads(path.read_text())['annotations']}
        for name, _, _ in (row for part in parts for row in split[part]):
            image_id, annotation_id = map(int, Path(name).stem.split('_'))
            source = args.data_root / 'coco' / year / f'COCO_{year}_{image_id:012d}.jpg'
            jobs.append((source, args.data_root / 'coco_crops' / 'crops' / name, boxes[annotation_id]))
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(crop, jobs))
    print(f'{len(jobs)} crops ready')


if __name__ == '__main__':
    main()
