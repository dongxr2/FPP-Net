"""Single-stream CUDA training for the archived 2048-bin experiment.

Call via run.py train-cuda. Graph capture covers forward/backward and Adam
moment updates. Bias-corrected parameter updates use the original scalar order.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import FPPNet, SPECS
from train_cpu import batches, balanced, choose


def adam_scalars():
    # Match the default PyTorch cosine schedule and Adam bias corrections.
    opt = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 120, eta_min=1e-5)
    out = []
    for _ in range(120):
        lr = opt.param_groups[0]["lr"]
        for _ in range(16):
            t = len(out) + 1
            out.append(((1 - .999 ** t) ** .5, -lr / (1 - .9 ** t)))
        opt.step()
        sched.step()
    return out


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, dataset, z, a):
        self.dataset = dataset
        self.z = z
        c = SPECS[dataset][0]
        self.x = torch.from_numpy(np.array(a[:, :c], order="C")).cuda()
        self.residual = torch.from_numpy(np.array(a[:, c:], order="C")).cuda()
        self.y = torch.tensor(z["label"], device="cuda", dtype=torch.long)
        self.net = FPPNet(dataset).cuda()
        self.params = list(self.net.parameters())
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.losses = torch.zeros(1920, device="cuda")
        self.steps = adam_scalars()
        self.ids = torch.arange(96, device="cuda")
        self.stream = torch.cuda.current_stream()
        for _ in range(4):
            self.update_moments()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        self.update_moments()
        self.graph.capture_end()
        self.stream.synchronize()

    def update_moments(self):
        self.net.zero_grad(set_to_none=True)
        y = self.y[self.ids]
        x = self.x[self.ids]
        altered = x - 0.5 * (x - self.residual[self.ids] - x.mean(-1, keepdim=True))
        out = self.net(torch.cat([self.x[self.ids], altered], dim=0))
        self.loss = 0.5 * (nn.functional.cross_entropy(out[:96], y)
                           + nn.functional.cross_entropy(out[96:], y))
        self.loss.backward()
        with torch.no_grad():
            grads = [p.grad for p in self.params]
            torch._foreach_lerp_(self.m, grads, 1 - .9)
            torch._foreach_mul_(self.v, .999)
            torch._foreach_addcmul_(self.v, grads, grads, 1 - .999)
            self.root = torch._foreach_sqrt(self.v)

    @torch.no_grad()
    def score(self, val, vi):
        self.net.eval()
        chunks = torch.tensor_split(vi, math.ceil(len(vi) / 256))
        p = torch.cat([self.net(self.x[b]).softmax(1) for b in chunks]).cpu().numpy()
        y, r = self.z["label"][val], self.z["record"][val]
        win = balanced(y, p.argmax(1))
        blocks = [np.flatnonzero(r == record) for record in np.unique(r)]
        rec = balanced(y[[b[0] for b in blocks]], np.array([p[b].mean(0).argmax() for b in blocks]))
        return [rec, win] if self.dataset == "kaist" else [win, rec]

    def fit(self, indices, seed, val=None, keep=()):
        if self.stream != torch.cuda.current_stream():
            raise RuntimeError("CUDA stream has changed")
        seed_all(seed)
        self.net.load_state_dict(FPPNet(self.dataset).state_dict())
        torch._foreach_zero_(self.m)
        torch._foreach_zero_(self.v)
        sampler = np.stack(list(batches(self.z, indices, seed, 1920)))
        batch = torch.from_numpy(sampler).cuda()
        if val is not None:
            vi = torch.tensor(val, device="cuda")
        hist, saved = [], {}
        n = len(self.params)
        for ep in range(1, 121):
            self.net.train()
            for t in range(16 * (ep - 1), 16 * ep):
                self.ids.copy_(batch[t])
                self.graph.replay()
                denom, coeff = self.steps[t]
                with torch.no_grad():
                    torch._foreach_div_(self.root, [denom] * n)
                    torch._foreach_add_(self.root, 1e-8)
                    torch._foreach_addcdiv_(self.params, self.m, self.root, [coeff] * n)
                    self.losses[t].copy_(self.loss.detach())
            if ep % 10 == 0:
                if val is not None:
                    hist.append(self.score(val, vi))
                if ep in keep:
                    saved[ep] = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        if not np.isfinite(self.losses.cpu().numpy()).all():
            raise ValueError("Non-finite training loss")
        return hist, saved


def train(dataset, split, z, cache, seed, output):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fold = split["target"]
    folder = output / dataset / f"fold{fold}" / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        seed_all(20261014)
        runner = Trainer(dataset, z, cache)
        hist = []
        for inner in split["inner"]:
            keep = range(10, 121, 10) if dataset == "ceitec" else ()
            scores, saved = runner.fit(inner["train"], seed, inner["val"], keep=keep)
            hist.append(scores)
        epoch = choose(hist)
        if dataset == "kaist":
            _, saved = runner.fit(split["train"], seed, keep=[epoch, 120])
        stream.synchronize()
    meta = dict(dataset=dataset, mode="grid2048", fold=fold, seed=seed, epoch=epoch)
    torch.save(dict(meta, state_dict=saved[epoch]), folder / "selected.pt")
    torch.save(dict(meta, epoch=120, state_dict=saved[120]), folder / "fixed120.pt")
    # Compare with the released tensors only after all training and selection.
    archived = Path(__file__).parent / "checkpoints" / dataset / f"fold{fold}" / f"{seed}.pt"
    ref = torch.load(archived, weights_only=True, map_location="cpu")
    match = all(torch.equal(v, ref["state_dict"][k]) for k, v in saved[epoch].items())
    info = dict(meta, validation=hist, interval=10, device=torch.cuda.get_device_name(),
                archived_epoch=ref["epoch"], tensors_equal=match)
    (folder / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{dataset} fold {fold}, seed {seed}: selected epoch {epoch}, "
          f"archive {ref['epoch']}, identical tensors {match}")
