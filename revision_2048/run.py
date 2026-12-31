"""Reproduce the 2048-bin revision on one CPU. Run with --help for the commands."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE")
if sys.argv[1:2] == ["train-cuda"]:
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_DEVICE_MAX_CONNECTIONS="1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
elif os.name == "nt":
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    handle = wintypes.HANDLE(kernel.GetCurrentProcess())
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(allowed.value & -allowed.value)):
        raise ctypes.WinError(ctypes.get_last_error())

import numpy as np
import torch
from model import BINS, SPECS, FPPNet, spectrum

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.autograd.set_multithreading_enabled(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = tuple(range(20261014, 20261026))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(dataset):
    records = json.loads((ROOT / f"data/manifests/{dataset}_records.json").read_bytes())
    splits = json.loads((ROOT / "configs/splits.json").read_bytes())
    splits = sorted([s for s in splits if s["dataset"] == dataset], key=lambda s: s["target"])
    with np.load(HERE / f"reference/{dataset}.npz", allow_pickle=False) as f:
        z = dict(f)
    n = SPECS[dataset][-1]
    require(np.array_equal(z["seeds"], SEEDS), "Wrong seed order")
    p = z["probability"]
    require(p.shape == (12, n) and ((p >= 0) & (p <= 1)).all(), "Invalid predictions")
    cursor = 0
    for r in records:
        require(r["offset"] == cursor, "Offset mismatch")
        part = slice(cursor, cursor + r["windows"])
        for k in ("label", "record", "domain"):
            require((z[k][part] == r[k]).all(), f"Mismatch in {k}")
        cursor += r["windows"]
    require(cursor == n and [s["target"] for s in splits] == [0, 1, 2], "Coverage mismatch")
    require(np.array_equal(np.sort(np.concatenate([s["test"] for s in splits])), np.arange(n)),
            "Outer tests must partition the windows")
    for s in splits:
        test = set(s["test"])
        require(test == set(np.flatnonzero(z["domain"] == s["target"])), "Wrong test domain")
        require(len(s["inner"]) == (2 if dataset == "kaist" else 1), "Validation count")
        for inner in s["inner"]:
            a, b = set(inner["train"]), set(inner["val"])
            require(not (a & b or (a | b) & test) and len(a | b | test) == n, "Overlapping folds")
            require(set(s["train"]) == (a | b if dataset == "kaist" else a), "Wrong refit set")
            for key in (["record", "load"] if dataset == "ceitec" else ["record", "domain"]):
                u, v, w = [set(z[key][list(k)]) for k in (a, b, test)]
                require(not (u & v or (u | v) & w), f"Leakage across {key}")
    return records, splits, z


def check_features(dataset, a):
    c, _, _, n = SPECS[dataset]
    require(a.shape == (n, 2 * c, BINS) and a.dtype == np.dtype("<f4"), "Wrong cache layout")
    for r in read_csv("features.csv"):
        if r["dataset"] == dataset:
            start = int(r["offset"])
            raw = a[start:start + int(r["windows"])].tobytes()
            require(hashlib.sha256(raw).hexdigest() == r["sha256_float32_LE"],
                    f"Feature hash mismatch for {dataset} record {r['record']}")


def raw_record(path, dataset):
    if dataset == "kaist":
        from nptdms import TdmsFile
        td = TdmsFile.read(path)
        channel, = [c for g in td.groups() for c in g.channels()]
        require(channel.path.endswith("ai3'"), "Unexpected vibration channel")
        x = channel[:].reshape(-1, 1, 5120)
        return x, np.arange(len(x)) * 5120
    from scipy.io import loadmat
    names = ["Currents_SubSys1_" + phase for phase in "ABC"]
    mat = loadmat(path, variable_names=["Speed_rpm"] + names)
    speed = mat["Speed_rpm"].ravel()
    n = len(speed) // 1710 * 1710
    rpm = speed[:n].reshape(-1, 1710)
    valid = (rpm.min(1) >= 500) & (rpm.max(1) <= 4000)
    current = np.stack([mat[name].ravel()[:n].reshape(-1, 1710) for name in names], 1)
    return current[valid], np.flatnonzero(valid) * 1710


def prepare(dataset, records, z, raw_root, cache):
    c, _, _, n = SPECS[dataset]
    if cache.exists():
        raise FileExistsError(f"{cache} already exists. Use a new output directory.")
    raw_root = raw_root.resolve(strict=True)
    files = {}
    wanted = {r["filename"] for r in records}
    for path in raw_root.rglob("*"):
        if path.name in wanted and path.is_file():
            files.setdefault(path.name, []).append(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", shape=(n, 2*c, BINS), dtype="<f4")
    for r in records:
        path = next((f for f in files.get(r["filename"], []) if digest(f) == r["sha256_raw_file"]), None)
        require(path is not None, f"Missing source or wrong SHA-256 for {r['filename']}")
        raw, starts = raw_record(path, dataset)
        part = slice(r["offset"], r["offset"] + r["windows"])
        require(np.array_equal(starts, z["start"][part]), f"Window mismatch for {path.name}")
        out[part] = spectrum(raw, dataset, training_cache=True)
        require(np.array_equal(spectrum(raw[:1], dataset), out[part][:1, :c]), "Frontend mismatch")
    out.flush()
    check_features(dataset, out)
    del out
    tmp.rename(cache)
    print(f"{dataset}: rebuilt {n} windows from {len(records)} verified raw files -> {cache}")


def checked_models(dataset):
    rows = [r for r in read_csv("checkpoints.csv") if r["dataset"] == dataset]
    index = {(int(r["fold"]), int(r["seed"])): r for r in rows}
    require(len(rows) == len(index) == 36, "Need 36 unique checkpoints per dataset")
    for fold in range(3):
        for j, seed in enumerate(SEEDS):
            r = index[fold, seed]
            path = HERE / r["filename"]
            require(digest(path) == r["sha256"], f"Weight hash mismatch for {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            require((state["dataset"], state["fold"], state["seed"], state["mode"], state["epoch"])
                    == (dataset, fold, seed, "grid2048", int(r["epoch"])), "Checkpoint mismatch")
            net = FPPNet(dataset)
            net.load_state_dict(state["state_dict"], strict=True)
            require(sum(p.numel() for p in net.parameters()) == int(r["parameters"]), "Size mismatch")
            yield fold, j, net.eval()


def macro(z, p, record):
    y, domain = z["label"], z["domain"]
    if record:
        blocks = [np.flatnonzero(z["record"] == r) for r in np.unique(z["record"])]
        first = [b[0] for b in blocks]
        p = np.stack([p[:, b].mean(axis=1) for b in blocks], axis=1)
        y, domain = y[first], domain[first]
    flags = p > 0.5
    values = [np.mean(flags[:, (domain == fold) & (y == label)] == label, axis=1)
              for fold in range(3) for label in (0, 1)]
    return np.mean(values, axis=0) * 100, flags


def report(dataset, z, p, compare):
    data = [r for r in read_csv("results/runs.csv") if r["dataset"] == dataset]
    ref = z["probability"]
    for kind, names in [("single", list(map(str, SEEDS))), ("group", list("ABCD"))]:
        scores, original = (p, ref) if kind == "single" else (
            p.reshape(4, 3, -1).mean(1), ref.reshape(4, 3, -1).mean(1))
        for record, key in [(False, "window_BA"), (True, "record_BA")]:
            actual, flags = macro(z, scores, record)
            expected = {r["run"]: float(r[key]) for r in data if r["kind"] == kind}
            target = np.array([expected[k] for k in names])
            _, flags0 = macro(z, original, record)
            diff = np.count_nonzero(flags != flags0)
            if compare:
                np.testing.assert_allclose(actual, target, rtol=0, atol=1e-9)
            print(f"{dataset:7} {kind:6} {key:9} {actual.mean():.5f} +/- {actual.std(ddof=1):.5f}"
                  f"   changed decisions {diff}/{flags.size}")
            if not compare and diff:
                print(f"  archived BA {target.mean():.5f} +/- {target.std(ddof=1):.5f}")


@torch.inference_mode()
def evaluate(dataset, splits, z, cache, output):
    c = SPECS[dataset][0]
    pred = np.full_like(z["probability"], np.nan)
    for f, j, net in checked_models(dataset):
        for ids in np.array_split(splits[f]["test"], (len(splits[f]["test"]) + 127) // 128):
            x = torch.from_numpy(np.ascontiguousarray(cache[ids, :c]))
            pred[j, ids] = net(x).softmax(1)[:, 1].numpy()
    require(np.isfinite(pred).all(), "Incomplete predictions")
    delta = np.abs(pred - z["probability"])
    print(f"{dataset}: max |probability change| {delta.max():.8g}, mean {delta.mean():.8g}")
    report(dataset, z, pred, False)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        with (output / f"{dataset}_cpu.npz").open("xb") as stream:
            np.savez_compressed(stream, **dict(z, probability=pred))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "prepare", "evaluate", "train", "train-cuda"])
    parser.add_argument("--dataset", choices=list(SPECS))
    parser.add_argument("--raw", type=Path, help="Directory containing the original TDMS or MAT files")
    parser.add_argument("--cache", type=Path, default=Path("data2048"))
    parser.add_argument("--output", type=Path, help="New evaluation results or reference-training directory")
    parser.add_argument("--fold", type=int, choices=range(3))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.command in ("prepare", "train", "train-cuda") and args.dataset is None:
        parser.error("Specify one --dataset for this command")
    if args.command == "prepare" and args.raw is None:
        parser.error("Supply --raw for prepare")
    if args.command in ("train", "train-cuda") and None in (args.fold, args.seed, args.output):
        parser.error("Supply --seed, --fold and --output for train")
    for dataset in ([args.dataset] if args.dataset else SPECS):
        records, splits, z = source(dataset)
        path = args.cache / f"{dataset}_grid2048.npy"
        if args.command == "prepare":
            prepare(dataset, records, z, args.raw, path)
        elif args.command == "verify":
            count = sum(1 for _ in checked_models(dataset))
            print(f"{dataset}: {count} checkpoints verified, {len(records)} records")
            report(dataset, z, z["probability"], True)
        else:
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            check_features(dataset, a)
            if args.command == "evaluate":
                evaluate(dataset, splits, z, a, args.output)
            else:
                if args.command == "train-cuda":
                    from train_cuda import train
                else:
                    from train_cpu import train
                train(dataset, splits[args.fold], z, a, args.seed, args.output)


if __name__ == "__main__":
    main()
