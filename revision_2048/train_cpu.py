"""Portable single-core reference for the selected-epoch protocol.

The archived checkpoints were trained on a GPU. CPU random streams and rounding
can change the selected epoch. Use verify/evaluate to reproduce the paper.
"""
import json
import math
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from model import FPPNet, SPECS, training_pair


def batches(z, indices, seed, count):
    """Draw class, then a record of that class, then a window in the record."""
    indices = np.asarray(indices)
    labels, records = z["label"], z["record"]
    by_class = [[], []]
    for r in np.unique(records[indices]):
        subset = indices[records[indices] == r]
        by_class[int(labels[subset[0]])].append(subset)
    draw = np.random.default_rng(seed).integers
    for _ in range(count):
        batch = np.empty(96, dtype=np.int64)
        for j, label in enumerate(draw(0, 2, 96)):
            candidates = by_class[label]
            windows = candidates[draw(len(candidates))]
            batch[j] = windows[draw(len(windows))]
        yield batch


def balanced(y, predicted):
    return float(np.mean([np.mean(predicted[y == label] == label) for label in (0, 1)]))


@torch.inference_mode()
def validate(net, dataset, cache, z, val):
    net.eval()
    c = SPECS[dataset][0]
    scores = []
    for ids in np.array_split(val, math.ceil(len(val) / 256)):
        x = torch.from_numpy(np.ascontiguousarray(cache[ids, :c]))
        scores.append(net(x).softmax(1).numpy())
    p = np.concatenate(scores)
    y, r = z["label"][val], z["record"][val]
    window = balanced(y, p.argmax(1))
    parts = [np.flatnonzero(r == record) for record in np.unique(r)]
    record = balanced(y[[b[0] for b in parts]], np.array([p[b].mean(0).argmax() for b in parts]))
    return [record, window] if dataset == "kaist" else [window, record]


def fit(dataset, z, cache, seed, indices, val=None, epochs=120):
    torch.manual_seed(seed)
    net = FPPNet(dataset)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-5)
    sampler = batches(z, indices, seed, 16 * epochs)
    history, best, selected = [], None, None
    for epoch in range(1, epochs + 1):
        net.train()
        for _ in range(16):
            ids = next(sampler)
            x, companion = training_pair(torch.from_numpy(cache[ids]))
            y = torch.from_numpy(z["label"][ids]).long()
            opt.zero_grad(set_to_none=True)
            first, second = net(torch.cat([x, companion], dim=0)).chunk(2)
            loss = 0.5 * (cross_entropy(first, y) + cross_entropy(second, y))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            opt.step()
        schedule.step()
        if val is not None and epoch % 10 == 0:
            score = validate(net, dataset, cache, z, val)
            history.append(score)
            if best is None or score > best:
                best = score
                selected = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return history, net.state_dict() if val is None else selected


def choose(histories):
    average = np.mean(histories, axis=0)
    j = max(range(len(average)), key=lambda i: tuple(average[i]))
    return (j + 1) * 10


def train(dataset, split, z, cache, seed, output):
    torch.use_deterministic_algorithms(True)
    fold = split["target"]
    folder = output / dataset / f"fold{fold}" / str(seed)
    folder.mkdir(exist_ok=False, parents=True)
    histories = []
    for part in split["inner"]:
        history, state = fit(dataset, z, cache, seed, part["train"], val=part["val"])
        histories.append(history)
    epoch = choose(histories)
    if dataset == "kaist":
        _, state = fit(dataset, z, cache, seed, split["train"], epochs=epoch)
    meta = dict(dataset=dataset, mode="grid2048", fold=fold, seed=seed, epoch=epoch)
    torch.save(dict(meta, state_dict=state), folder / "selected.pt")
    info = dict(meta, validation=histories, interval=10, device="cpu")
    (folder / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Selected epoch {epoch} from source domains. Saved to {folder}")
