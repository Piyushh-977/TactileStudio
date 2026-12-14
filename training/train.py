"""Train the scan restoration network and export a portable OpenCV model."""
import argparse
import copy
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import SEED, clean, images, patch, scan


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Restorer(nn.Module):
    """Two pooling stages with skip connections to preserve thin marks."""
    def __init__(self):
        super().__init__()
        self.high = block(1, 8)
        self.mid = block(8, 16)
        self.low = block(16, 24)
        self.up1 = block(40, 16)
        self.up2 = block(24, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        a = self.high(x)
        b = self.mid(F.max_pool2d(a, 2))
        c = self.low(F.max_pool2d(b, 2))
        d = self.up1(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        e = self.up2(torch.cat([F.interpolate(d, scale_factor=2), a], 1))
        return self.head(e)


def batch(items, rng, n, device):
    targets = [patch(items[i], rng) for i in rng.integers(len(items), size=n)]
    scans = [scan(mask, rng) for mask in targets]
    def tensor(xs):
        return torch.from_numpy(np.stack(xs)[:, None].astype(np.float32)).to(device)
    return 1 - tensor(scans)/255., tensor(targets)


def export(model, path):
    model.cpu().eval()
    inp = torch.rand(1,1,96,96)
    with torch.no_grad():
        torch.onnx.export(model, inp, str(path), input_names=["scan"], output_names=["logits"],
                          dynamic_axes={k:{2:"height",3:"width"} for k in ("scan","logits")},
                          dynamo=False, opset_version=17)
        net = cv.dnn.readNetFromONNX(str(path))
        test = torch.rand(1,1,184,276)
        net.setInput(test.numpy())
        np.testing.assert_allclose(net.forward(), model(test).numpy(), rtol=.001, atol=.001)


def train(root, out, steps, device, manifest):
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    out.mkdir(exist_ok=True, parents=True)
    rows = json.loads(manifest.read_text()) if manifest else images(root)
    (out/"split.json").write_text(json.dumps(rows, indent=2))
    counts = {s:sum(x["split"]==s for x in rows) for s in ["train","validation","test"]}
    print(counts, flush=True)
    train_set, val_set = [[clean(root,row) for row in rows if row["split"]==s]
                          for s in ("train","validation")]
    model = Restorer().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0003)
    val_x, val_y = batch(val_set, np.random.default_rng(962), 48, device)
    log = dict(seed=SEED, steps=steps, patches_per_step=12, counts=counts, device=device,
               parameters=sum(p.numel() for p in model.parameters()), history=[])
    best, best_model = -1, None
    t0 = time.monotonic()
    for step in range(1,steps+1):
        model.train()
        x, y = batch(train_set, rng, 12, device)
        outp = model(x)
        probs = outp.sigmoid()
        dice = (2*(probs*y).sum()+1) / (probs.sum()+y.sum()+1)
        loss = F.binary_cross_entropy_with_logits(outp, y) + .8*(1-dice)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 50 == 0 or step in {1,steps}:
            model.eval()
            with torch.no_grad():
                pred = model(val_x)>0
                f1 = float((2*(pred*val_y).sum())/(pred.sum()+val_y.sum()))
            event = dict(step=step, loss=round(loss.item(),5), validation_f1=round(f1,5))
            log["history"].append(event)
            print(event, round(time.monotonic()-t0,1), "s", flush=True)
            if f1 > best:
                best, best_model = f1, copy.deepcopy(model)
                log["best_step"] = step
                torch.save(best_model.state_dict(), out/"best.pt")
                (out/"training.json").write_text(json.dumps(log, indent=2))
    (out/"training.json").write_text(json.dumps(log, indent=2))
    export(best_model, out/"restore.onnx")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=800)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--manifest",type=Path)
    args=parser.parse_args()
    train(args.root,args.out,args.steps,args.device,args.manifest)
