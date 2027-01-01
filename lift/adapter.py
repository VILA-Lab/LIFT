import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import eigh


class RetainInactiveLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.zeros(base.out_features, rank))
        self.register_buffer('Vt', torch.zeros(rank, base.in_features))

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.Vt.T) @ self.A.T)

    def merge(self):
        self.base.weight += self.scale * (self.A @ self.Vt)


class RetainInactiveAttention(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        dim = base.embed_dim
        self.in_A = nn.Parameter(torch.zeros(3 * dim, rank))
        self.out_A = nn.Parameter(torch.zeros(dim, rank))
        self.register_buffer('in_Vt', torch.zeros(rank, dim))
        self.register_buffer('out_Vt', torch.zeros(rank, dim))

    def weights(self):
        return (self.base.in_proj_weight + self.scale * (self.in_A @ self.in_Vt),
                self.base.out_proj.weight + self.scale * (self.out_A @ self.out_Vt))

    def forward(self, x):
        in_weight, out_weight = self.weights()
        return F.multi_head_attention_forward(
            x, x, x, self.base.embed_dim, self.base.num_heads, in_weight, self.base.in_proj_bias,
            None, None, False, 0.0, out_weight, self.base.out_proj.bias, need_weights=False)[0]

    def merge(self):
        in_weight, out_weight = self.weights()
        self.base.in_proj_weight.copy_(in_weight)
        self.base.out_proj.weight.copy_(out_weight)


class AdaptedBlock(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.attn = RetainInactiveAttention(base.attn, rank, alpha)
        self.c_fc = RetainInactiveLinear(base.mlp.c_fc, rank, alpha)
        self.c_proj = RetainInactiveLinear(base.mlp.c_proj, rank, alpha)

    def forward(self, x):
        x = x + self.attn(self.base.ln_1(x))
        return x + self.c_proj(self.base.mlp.gelu(self.c_fc(self.base.ln_2(x))))


class LIFTAdapter(nn.Module):
    def __init__(self, visual, rank=16, alpha=16.0):
        super().__init__()
        visual.requires_grad_(False)
        self.blocks = nn.ModuleList(AdaptedBlock(b, rank, alpha) for b in visual.transformer.resblocks[-2:])
        self.ln_post = visual.ln_post.requires_grad_(True)
        self.proj = visual.proj

    def forward(self, tokens):
        x = tokens.transpose(0, 1)
        for block in self.blocks:
            x = block(x)
        return self.ln_post(x.transpose(0, 1)[:, 0]) @ self.proj

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter_state(self):
        return {k: v.cpu().clone() for k, v in self.state_dict().items()
                if k.endswith(('A', 'Vt')) or k.startswith('ln_post')}

    @torch.no_grad()
    def merge(self):
        for block in self.blocks:
            for layer in (block.attn, block.c_fc, block.c_proj):
                layer.merge()


def layer_inputs(block, x):
    attn = block.attn
    h = block.ln_1(x)
    inputs = {'attn.in_Vt': h}
    length, batch, dim = h.shape
    q, k, v = (t.reshape(length, batch, attn.num_heads, -1).permute(1, 2, 0, 3)
               for t in F.linear(h, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1))
    weights = F.softmax(q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5, dim=-1)
    h = (weights @ v).permute(2, 0, 1, 3).reshape(length, batch, dim)
    inputs['attn.out_Vt'] = h
    x = x + attn.out_proj(h)
    h = block.ln_2(x)
    inputs['c_fc.Vt'] = h
    h = block.mlp.gelu(block.mlp.c_fc(h))
    inputs['c_proj.Vt'] = h
    return x + block.mlp.c_proj(h), inputs


@torch.no_grad()
def second_moments(visual, tokens, device, batch_size=16):
    sums = {}
    for batch in tokens.split(batch_size):
        x = batch.to(device).permute(1, 0, 2).contiguous()
        for i, block in enumerate(visual.transformer.resblocks[-2:]):
            x, inputs = layer_inputs(block, x)
            for name, h in inputs.items():
                h = h.reshape(-1, h.shape[-1]).double()
                key = f'blocks.{i}.{name}'
                sums[key] = sums.get(key, 0) + h.T @ h
    count = tokens.shape[0] * tokens.shape[1]
    return {key: (total / (count - 1)).cpu().numpy() for key, total in sums.items()}


def retain_inactive_bases(visual, forget_tokens, retain_tokens, rank, ridge, device):
    forget = second_moments(visual, forget_tokens, device)
    retain = second_moments(visual, retain_tokens, device)
    bases = {}
    for key, f in forget.items():
        r = retain[key]
        f, r = 0.5 * (f + f.T), 0.5 * (r + r.T) + ridge * np.eye(len(r))
        values, vectors = eigh(f, r)
        v = torch.from_numpy(vectors[:, np.argsort(-values)[:rank]]).float()
        bases[key] = (v / v.norm(dim=0, keepdim=True)).T.contiguous()
    return bases
