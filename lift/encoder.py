import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import clip


class ImageList(Dataset):
    def __init__(self, samples, preprocess):
        self.samples, self.preprocess = samples, preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        with Image.open(self.samples[i].path) as image:
            return self.preprocess(image)


def load_clip(name, device, download_root='weights'):
    model, preprocess = clip.load(name, device='cpu', download_root=download_root)
    return model.float().to(device).eval(), preprocess


@torch.no_grad()
def encode_images(visual, samples, preprocess, device, tokens=False, batch_size=64, workers=4):
    loader = DataLoader(ImageList(samples, preprocess), batch_size=batch_size, num_workers=workers, pin_memory=True)
    features, cached = [], []
    hook = None
    if tokens:
        block = visual.transformer.resblocks[-3]
        hook = block.register_forward_hook(lambda _, __, out: cached.append(out.permute(1, 0, 2).cpu()))
    for images in loader:
        features.append(F.normalize(visual(images.to(device)).float(), dim=-1).cpu())
    if tokens:
        hook.remove()
        return torch.cat(features), torch.cat(cached)
    return torch.cat(features)


@torch.no_grad()
def encode_text(model, texts, device, batch_size=256):
    batches = [clip.tokenize(texts[i:i + batch_size], truncate=True) for i in range(0, len(texts), batch_size)]
    return torch.cat([F.normalize(model.encode_text(b.to(device)).float(), dim=-1).cpu() for b in batches])


def encode_classes(model, names, prompt, device):
    return encode_text(model, [prompt.format(name.replace('_', ' ')) for name in names], device, batch_size=1024)
