"""CPU inference subset of the offline training module."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
RU = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
DIGITS = "0123456789"
ALIAS = dict(zip("ABCEHKMOPTX", "АВСЕНКМОРТХ"))
LABELS = list(RU + DIGITS + "DFGIJLNQRSUVWYZ") + ["OTHER"]
SIDE = 32


def tile(image):
    """Distance from median border colour in premultiplied RGBA, then tight crop."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32).copy()
    rgba[:, :, :3] *= rgba[:, :, 3:] / 255
    edges = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])
    d = np.abs(rgba - np.median(edges, axis=0)).max(axis=2)
    peak = float(np.percentile(d, 99.5))
    if peak < 15:
        return np.zeros((SIDE, SIDE), dtype=np.uint8)
    gray = Image.fromarray(np.clip(d * (255 / peak), 0, 255).astype(np.uint8))
    box = gray.point(lambda x: 255 if x >= 60 else 0).getbbox()
    out = Image.new("L", (SIDE, SIDE))
    if box:
        g = ImageOps.contain(gray.crop(box), (26, 26), Image.Resampling.LANCZOS)
        out.paste(g, ((SIDE-g.width)//2, (SIDE-g.height)//2))
    return np.asarray(out)


def network():
    from torch import nn
    layers = []
    channels = 1
    for size in (32, 48, 80):
        for _ in range(2):
            layers.extend([nn.Conv2d(channels, size, 3, padding=1, bias=False),
                           nn.BatchNorm2d(size), nn.ReLU(inplace=True)])
            channels = size
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.2), nn.Linear(80*4*4, len(LABELS)))


def load(path,device):
    import torch
    m = network()
    saved = torch.load(path,map_location="cpu",weights_only=True)
    if saved["classes"] != LABELS:
        raise ValueError("Wrong model alphabet")
    m.load_state_dict(saved["state"])
    return m.to(device).eval()



class Reader:
    """Initialize once. Read static images in message order. No Telegram connection."""
    def __init__(self, model=BASE/"emoji_letters.pt", device="cpu", threshold=.9):
        self.device = device
        self.model = load(model,device)
        self.threshold = threshold

    def read(self, images):
        import torch
        if not images:
            return []
        tiles = np.stack([tile(im) for im in images])
        x = torch.from_numpy(tiles).float().unsqueeze(1).to(self.device)/255
        with torch.inference_mode():
            vals, ids = self.model(x).softmax(1).max(1)
        output = []
        for a,i,v in zip(tiles,ids.tolist(),vals.tolist()):
            raw = LABELS[i]
            ok = raw!="OTHER" and v>=self.threshold and a.any()
            output.append(dict(char=raw if ok else "?", top=raw, score=round(v,5) if a.any() else 0.))
        return output


