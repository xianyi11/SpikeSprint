#!/usr/bin/env python
"""Standalone evaluator for QANN-dyht-6level checkpoints (no spike_quan_layer
imports — inference math re-implemented: MyQuan / DyHT_ReLU / softmax-free
attention). Baseline before weight quantization + optional PTQ rows.

  python eval_qann.py --ckpt /data/QANN-dyht-6level-78.66.pth \
      --data /data/ImageNet/val [--limit 2000] [--wbits 0|8|5|4] [--bs 256]
"""
import argparse, time
import torch, torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
import torchvision.transforms as T

LEVEL = 6

class Quan(nn.Module):
    """MyQuan inference: y = s_eff * clamp(round(x/s_eff), lo, hi)."""
    def __init__(self, sym, smax_shape=()):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(1.0))
        self.s_max = nn.Parameter(torch.ones(smax_shape) * 1000.0, requires_grad=False)
        import os
        symlo = int(os.environ.get('SYMLO', '-2'))
        if sym: self.lo, self.hi = symlo, LEVEL // 2 - 1                 # [lo, 2]
        else:   self.lo, self.hi = 0, LEVEL // 2 - 1   # [0,2] — verified vs reference eval (78.66)
    def forward(self, x):
        s = torch.minimum(self.s.abs(), self.s_max.reshape(()).abs())
        return s * torch.clamp(torch.floor(x / s + 0.5), self.lo, self.hi)  # ref: floor(x+.5)

class DyHT(nn.Module):  # DyHT: hardtanh(alpha*x+beta, -1, 1) * gamma (wrapper: norm quan sym)
    def __init__(self, C):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(C) * 0.25)
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(C))
    def forward(self, x):
        return torch.nn.functional.hardtanh(self.alpha * x + self.beta, -1.0, 1.0) * self.gamma

class QAttn(nn.Module):  # QAttention_without_softmax, /N path
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.scale = self.dh ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        import os
        qkmode = os.environ.get('QKMODE', 'sym')
        qs = qkmode != 'asym'
        self.quan_q = Quan(sym=qs); self.quan_k = Quan(sym=qs)
        self.quan_v = Quan(sym=os.environ.get('VMODE', 'sym') != 'asym')
        self.attn_quan = Quan(sym=False)   # asym [0,2]; s_max=0.5=1/pos_max ✓
        self.after_attn_quan = Quan(sym=os.environ.get('AAQ','sym')!='asym')
        self.proj = nn.Linear(dim, dim, bias=True)
        divisor = os.environ.get('DIVN', '')
        self.divisor_override = int(divisor) if divisor else None
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.quan_q(q); k = self.quan_k(k); v = self.quan_v(v)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.attn_quan(attn / (self.divisor_override or N))
        x = self.after_attn_quan(attn @ v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))

class Mlp(nn.Module):
    def __init__(self, dim=768, hidden=3072):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.Sequential(nn.ReLU(), Quan(sym=False))
        self.fc2 = nn.Sequential(nn.Linear(hidden, dim))
    def forward(self, x): return self.fc2(self.act(self.fc1(x)))

class Block(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.norm1 = nn.Sequential(DyHT(dim), Quan(sym=__import__('os').environ.get('NRMQ','sym')!='asym', smax_shape=(1,)))
        self.attn = QAttn(dim, heads)
        self.norm2 = nn.Sequential(DyHT(dim), Quan(sym=__import__('os').environ.get('NRMQ','sym')!='asym', smax_shape=(1,)))
        self.mlp = Mlp(dim)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class PatchEmbed(nn.Module):
    def __init__(self, image_size=(224, 224), patch_size=16):
        super().__init__()
        self.image_size = tuple(image_size)
        self.patch_size = int(patch_size)
        self.padded_size = tuple(
            (value + self.patch_size - 1) // self.patch_size * self.patch_size
            for value in self.image_size
        )
        self.grid_size = tuple(value // self.patch_size for value in self.padded_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(3, 768, self.patch_size, self.patch_size)

    def forward(self, x):
        if tuple(x.shape[-2:]) != self.image_size:
            raise ValueError(
                f"expected image size {self.image_size}, got {tuple(x.shape[-2:])}"
            )
        pad_h = self.padded_size[0] - self.image_size[0]
        pad_w = self.padded_size[1] - self.image_size[1]
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return self.proj(x).flatten(2).transpose(1, 2)

class QViT(nn.Module):
    def __init__(self, depth=12, image_size=(224, 224)):
        super().__init__()
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        self.patch_embed = PatchEmbed(image_size=image_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, 768)
        )
        self.blocks = nn.ModuleList([Block() for _ in range(depth)])
        self.fc_norm = nn.Sequential(DyHT(768), Quan(sym=__import__('os').environ.get('FCNQ','sym')!='asym'))
        self.head = nn.Linear(768, 1000)
    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1)
        x = x + self.pos_embed
        for b in self.blocks: x = b(x)
        x = x[:, 1:].mean(1)          # global_pool without cls token
        return self.head(self.fc_norm(x))

def ptq_(model, bits):
    """Per-output-channel signed PTQ on block linears.

    This uses the checkpoint quantizer's ``floor(x + 0.5)`` rounding rather
    than PyTorch's ties-to-even ``round`` so this lightweight evaluator and the
    compact QANN/SNN conversion path have one weight contract.
    """
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
        raise ValueError("weight bits must be an integer in [2, 8]")
    n = 0
    for blk in model.blocks:
        for lin in [blk.attn.qkv, blk.attn.proj, blk.mlp.fc1, blk.mlp.fc2[0]]:
            W = lin.weight.data
            qmax = 2 ** (bits - 1) - 1
            s = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
            codes = torch.floor(W / s + 0.5).clamp(-qmax - 1, qmax)
            lin.weight.data = codes * s
            n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/data/QANN-dyht-6level-78.66.pth')
    ap.add_argument('--data', default='/data/ImageNet/val')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--wbits', type=int, default=0, help='0=FP baseline')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    import os
    tf32 = os.environ.get('TF32', '1') == '1'
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    dev = f'cuda:{args.gpu}'

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    sd = ck['model']
    model = QViT()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('missing:', missing)
    print('unexpected:', unexpected)
    assert not unexpected, 'unexpected keys — structure mismatch'
    if args.wbits:
        n = ptq_(model, args.wbits)
        print(f'PTQ: {n} linears -> W{args.wbits} per-channel symmetric')
    model.eval().to(dev)

    # their build_transform: crop_pct=0.9, mean/std=(0.5,)*3 (ckpt args)
    import os as _os
    if _os.environ.get('SQ','0')=='1':
        tf = T.Compose([T.Resize((224,224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    else:
        tf = T.Compose([T.Resize(248, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224), T.ToTensor(),
                    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    ds = tv.datasets.ImageFolder(args.data, tf)
    if args.limit:
        idx = torch.linspace(0, len(ds) - 1, args.limit).long().tolist()
        ds = torch.utils.data.Subset(ds, idx)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=8,
                                     pin_memory=True)
    c1 = c5 = n = 0
    t0 = time.time()
    with torch.no_grad():
        for img, tgt in dl:
            img, tgt = img.to(dev, non_blocking=True), tgt.to(dev, non_blocking=True)
            out = model(img)
            _, p5 = out.topk(5, 1)
            c1 += (p5[:, 0] == tgt).sum().item()
            c5 += (p5 == tgt[:, None]).any(1).sum().item()
            n += tgt.numel()
    tag = f'W{args.wbits}' if args.wbits else 'FP-weight'
    print(f'RESULT {tag}: top1={100*c1/n:.2f}% top5={100*c5/n:.2f}% '
          f'({n} imgs, {time.time()-t0:.0f}s)')

if __name__ == '__main__':
    main()
