"""Audit the main tables and observation times from out-of-fold probabilities.

Pure NumPy apart from the model/manifest checks shared with run.py.
Run directly from the repository root via python revision_2048/audit.py.
"""
from run import HERE, SEEDS, source, read_csv, macro, require, np


def aggregate(p, kind):
    if kind in ("group", "ensemble"):
        return p.reshape(4, 3, -1).mean(axis=1)
    return p


def compare(a, b, name):
    np.testing.assert_allclose(float(a), float(b), atol=1e-8, rtol=0, err_msg=name)


def tables(ds, z, controls):
    count = 0
    for r in read_csv("results/comparison.csv"):
        if r["dataset"] != ds:
            continue
        name = r["model"]
        p = aggregate(controls[name], r["kind"])
        require(p.shape == (int(r["n"]), len(z["label"])), f"Bad prediction shape for {name}")
        for is_record, key in [(False, "window_BA"), (True, "record_BA")]:
            scores = macro(z, p, is_record)[0]
            compare(scores.mean(), r[key], f"{ds}/{name}/{key}")
            if len(scores) > 1:
                compare(scores.std(ddof=1), r[key + "_sd"], f"{ds}/{name}/{key}/sd")
        count += 1
    require(count == 50, "Missing comparison rows")
    print(f"{ds}: {count} model/configuration rows checked")
    if ds == "ceitec":
        for side in ("low", "high"):
            mask = z["rpm_max"] < 1000 if side == "low" else z["rpm_min"] >= 3000
            small = {k: z[k][mask] for k in ("domain", "label", "record")}
            for r in read_csv("results/speed_holdout.csv"):
                if r["subset"] != side:
                    continue
                p = z["probability"][:, mask] if r["mode"] == "grid2048" else controls[side + "_new_hz"]
                scores = macro(small, aggregate(p, r["kind"]), False)[0]
                compare(scores.mean(), r["window_BA"], side)
                compare(scores.std(ddof=1), r["window_BA_sd"], side + "/sd")
            for r in read_csv("results/speed_joint.csv"):
                if r["side"] != side:
                    continue
                values = {}
                for mode in ("hz", "order"):
                    p = controls[f"{side}_{r['version']}_{mode}"]
                    scores = macro(small, aggregate(p, r["kind"]), False)[0]
                    compare(scores.mean(), r[mode], side + mode)
                    values[mode] = scores
                diff = values["order"] - values["hz"]
                compare(diff.mean(), r["delta_pp"], "paired speed difference")
                compare(diff.std(ddof=1), r["delta_pp_sd"], "paired speed sd")
        print("ceitec: speed holdouts and paired order comparisons checked")


def duration(ds, z):
    p = aggregate(z["probability"], "group")
    samples = 5120 if ds == "kaist" else 1710
    block = 600 if ds == "kaist" else 25
    cuts = np.flatnonzero((np.diff(z["record"]) != 0) | (np.diff(z["start"]) != samples)) + 1
    parts = np.split(np.arange(len(z["label"])), cuts)
    keep = np.concatenate([v[:len(v) // block * block] for v in parts])
    for r in read_csv("results/duration.csv"):
        if r["dataset"] != ds:
            continue
        indices = np.arange(p.shape[1]) if r["scope"] == "full" else keep
        record = r["length"] == "record"
        n = 1 if record else int(r["length"])
        ids = indices.reshape(-1, n)
        meta = {k: z[k][ids[:, 0]] for k in ("record", "label", "domain")}
        require(len(indices) == int(r["windows"]), "Incorrect matched subset")
        scores = macro(meta, p[:, ids].mean(axis=-1), record)[0]
        compare(scores.mean(), r["BA"], "duration")
        compare(scores.std(ddof=1), r["sd"], "duration sd")
    print(f"{ds}: observation times verified with {len(keep)} matched windows")


def selection(ds):
    entries = read_csv("results/source_validation.csv")
    for fold in range(3):
        for seed in SEEDS:
            rows = [r for r in entries if r["dataset"] == ds and
                    int(r["fold"]) == fold and int(r["seed"]) == seed]
            keys = ("source_record_BA", "source_window_BA")
            if ds == "ceitec":
                keys = keys[::-1]
            top = max(rows, key=lambda r: (float(r[keys[0]]), float(r[keys[1]]), -int(r["epoch"])))
            chosen = [r for r in rows if int(r["chosen"]) == 1]
            require(len(rows) == 12 and chosen == [top], "Checkpoint selection mismatch")
            saved, = [r for r in read_csv("checkpoints.csv") if r["dataset"] == ds and
                      int(r["fold"]) == fold and int(r["seed"]) == seed]
            require(saved["epoch"] == top["epoch"], "Checkpoint epoch mismatch")
    print(f"{ds}: 36 source-validation selections checked")


def record_counts(ds, z):
    g = aggregate(z["probability"], "group")
    for row in read_csv("results/records.csv"):
        if row["dataset"] != ds or row["kind"] != "group":
            continue
        ix = z["record"] == int(row["record"])
        f = g["ABCD".index(row["run"]), ix]
        compare(f.mean(), row["score"], "record probability")
        require(int(f.mean() > 0.5) == int(row["pred"]), "Incorrect prediction")
        require(int(np.sum((f > 0.5) != int(row["label"]))) == int(row["wrong_windows"]),
                "Incorrect window count")
    for th in (0.4, 0.5, 0.6):
        y = z["label"]
        blocks = [np.flatnonzero(z["record"] == r) for r in np.unique(z["record"])]
        ids = [b[0] for b in blocks]
        prob = np.stack([g[:, b].mean(1) for b in blocks], axis=1)
        ba = np.mean([((prob[:, (z["domain"][ids] == fold) & (y[ids] == klass)] > th)
                       == klass).mean(axis=1) for fold in range(3) for klass in (0, 1)], axis=0) * 100
        print(f"{ds}: threshold {th:.1f}, ensemble record BA {ba.mean():.5f}")


if __name__ == "__main__":
    for dataset in ("kaist", "ceitec"):
        _, _, data = source(dataset)
        with np.load(HERE / f"reference/{dataset}_controls.npz", allow_pickle=False) as f:
            controls = dict(f)
        controls["grid2048"] = data["probability"]
        tables(dataset, data, controls)
        duration(dataset, data)
        selection(dataset)
        record_counts(dataset, data)
    print("All checks passed.")
