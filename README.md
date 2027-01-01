<h1 align="center">LIFT: Feature Transport for Utility-Preserving CLIP Unlearning</h1>

<p align="center">
  <b>Official implementation of our paper</b>
  <a href="https://arxiv.org/abs/2612.42126"><img src="https://img.shields.io/badge/arXiv-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv" align="absmiddle"></a>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=NTeODecAAAAJ&amp;hl=vi">Tran Dinh Tien</a>
  &nbsp;&middot;&nbsp;
  <a href="https://zhiqiangshen.com/">Zhiqiang Shen</a>
</p>

<p align="center">VILA Lab, MBZUAI</p>

**LIFT** is a CLIP unlearning method that strongly forgets the target classes, making them difficult to recover, while
strongly preserving closely related retained classes and, in particular, the general utility of CLIP.

<p align="center">
  <img src="figure/lift.png" width="100%" alt="LIFT overview: (A) constructing cluster-specific anchors, (B) training setup">
</p>

## Setup

We use [micromamba](https://mamba.readthedocs.io) for setup and install the dependencies. (The code is tested with
**Python 3.10, PyTorch 2.11 and CUDA 12.8**.)

```bash
micromamba create -y -n lift python=3.10
micromamba activate lift

pip install torch==2.11.0 torchvision --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Download CLIP weights

The original CLIP ViT-B/16 weights are downloaded to `weights/` on the first run. To use a local file, pass
`--clip /path/to/ViT-B-16.pt`.

## Dataset Preparation

Link each dataset into `data/` (or pass another folder with `--data_root`):

| Dataset | `data/` path | Split file | Used in |
|---|---|---|---|
| Caltech-101 | `data/caltech-101/101_ObjectCategories` | `split_zhou_Caltech101.json` | all runs |
| Oxford Flowers | `data/oxford_flowers/jpg` | `split_zhou_OxfordFlowers.json` | all runs |
| FGVC Aircraft | `data/fgvc_aircraft/images` | `variants.txt`, `images_variant_*.txt` | all runs |
| UCF101 | `data/ucf101/UCF-101-midframes` | `split_zhou_UCF101.json` | all runs |
| Stanford Dogs | `data/stanford_dogs/Images` | included | whole-group |
| CUB-200 | `data/cub/images` | included | whole-group |
| Stanford Cars | `data/stanford_cars` | `split_zhou_StanfordCars.json` | whole-group, selective |
| COCO 2014 | `data/coco/{val2014,annotations}` | not needed | selective |
| Food-101 | `data/food-101/images` | `split_zhou_Food101.json` | selective |
| EuroSAT | `data/eurosat/2750` | `split_zhou_EuroSAT.json` | selective |
| DTD | `data/dtd/images` | `split_zhou_DescribableTextures.json` | selective |
| RESISC45 | `data/resisc45/images` | included | selective |
| DomainNet (real) | `data/domainnet/real` | included | selective |
| COCO crops | `data/coco_crops/crops` | included | selective |

For example, with the datasets prepared elsewhere on disk:

```bash
mkdir -p data
ln -s /path/to/caltech-101     data/caltech-101
ln -s /path/to/stanford_cars   data/stanford_cars
```

Download the `split_zhou_*.json` files by following [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md)
and place each one in its dataset folder. The included splits are in `splits/`.

The COCO crops are built from COCO `train2014`, `val2014` and the instance annotations:

```bash
python scripts/build_coco_crops.py --data_root data
```

## Whole-group forgetting

Forget all classes of Stanford Dogs, CUB-200 or Stanford Cars:

```bash
python run.py --whole_group cub          # one dataset
bash scripts/whole_group.sh              # all three datasets
```

## Selective forgetting

Forget some classes of a dataset and keep its other classes:

```bash
python run.py --request requests/cars_audi.json     # one request
bash scripts/selective.sh                           # all twelve requests
```

To forget other classes, write a JSON file with the dataset and the class names:

```json
{"dataset": "food101", "forget": ["steak", "sushi"]}
```

Each run trains three seeds, prints the metrics and writes the adapters and `results.json` to `outputs/`. Finished seeds
are loaded from there instead of being trained again. Every hyperparameter in `lift/trainer.py` can be set from the command
line, for example `--lambda_retain 2.0`.


## Acknowledgements

We sincerely thank the [CLIP](https://github.com/openai/CLIP) authors for releasing their model and code, which is included
in `clip/`. We also thank the authors of [CoOp](https://github.com/KaiyangZhou/CoOp) for the dataset splits.
