"""Train and summarize SPARK-GRN on the published target-gene and TF holdouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Lock
from time import time_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SUITES = ("BEELINE", "Paired_Multiomics", "Unpaired_Multiomics", "BEAR-GRN")
MODES = {"TG": "held_out_target", "TF": "held_out_tf"}
TRAINING = {"epochs": 200, "patience": 20, "selection_metric": "per_tf_auprc"}
PARTS = ("train", "validation", "test")
ARTIFACTS = ("best_model.pth", "training_history.csv", "test_scores.npy")
METRICS = ("macro_tf_ap", "macro_tf_auroc", "global_ap", "global_auroc", "macro_tf_prevalence", "prevalence")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def key(a, n):
    return a[:, 0].astype(np.int64) * n + a[:, 1]


def load_fold(t):
    with np.load(ROOT / t["split"], allow_pickle=False) as z:
        return {k: z[k] for k in (*PARTS, "validation_nodes", "test_nodes")}


def features(m, t):
    """Read the gene blocks in their original row order, preserving matrix layout."""
    spec = m["features"][t["feature"]]
    n_genes = spec["rna_shape"][0]
    result = {}
    start = 0
    for rel in spec["parts"]:
        with np.load(ROOT / rel, allow_pickle=False) as block:
            genes = block["genes"]
            stop = start + len(genes)
            for k in block.files:
                v = genes if k == "genes" else block[k]
                if k not in result:
                    shape = (n_genes,) if k == "genes" else tuple(spec[k + "_shape"])
                    order = "F" if v.flags.f_contiguous else "C"
                    result[k] = np.empty(shape, dtype=v.dtype, order=order)
                result[k][start:stop] = v
            start = stop
    need(start == n_genes, f"Incomplete feature data: {t['feature']}")
    return result["genes"], result["rna"], result.get("atac")


def check_fold(t, a, n):
    train, val, test = (a[k] for k in PARTS)
    for stage in PARTS:
        x = a[stage]
        need(x.shape == (t["counts"][stage], 3) and
             set(x[:, 2]) == {0, 1} and ((x[:, :2] >= 0) & (x[:, :2] < n)).all()
             and (x[:, 0] != x[:, 1]).all(), f"Bad {stage}: {t['id']}")
    keys = np.concatenate([key(x, n) for x in (train, val, test)])
    vn, tn = a["validation_nodes"], a["test_nodes"]
    axis = t["mode"] == "held_out_target"
    # Use the declared node lists, not only nodes present in the validation candidates.
    need(len(np.unique(keys)) == len(keys) and not np.intersect1d(vn, tn).size
         and not np.isin(train[:, :2], np.r_[vn, tn]).any() and not np.isin(val[:, :2], tn).any()
         and np.isin(val[:, int(axis)], vn).all() and np.isin(test[:, int(axis)], tn).all(),
         f"Node isolation or pair uniqueness failed: {t['id']}")
    for name in ("validation", "test"):
        x = a[name]
        count = np.bincount(x[:, 0].astype(np.int64) * 2 + x[:, 2], minlength=n * 2).reshape(n, 2)
        need((count > 0).all(axis=1).any(), f"No evaluable {name} TF: {t['id']}")


def group_tasks(rows):
    groups = {}
    for t in rows:
        groups.setdefault((t["suite"], t["feature"], t["mode"]), []).append(t)
    return list(groups.values())


def identity(t, a):
    return dict(task=t["id"], device=a.device, seed=t["seed"], counts=t["counts"],
                parameters=load_json(ROOT / t["config"]), selection=TRAINING["selection_metric"])


def completed(dest, ident):
    marker = dest / "done.json"
    if not marker.exists():
        return None
    record = load_json(marker)
    need(record["identity"] == ident, f"Settings changed; use a new --out directory: {dest}")
    if not all((dest / name).is_file() for name in ARTIFACTS):
        return None
    return record


def fit_one(m, t, a, dest, ident):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import torch_geometric
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from spark_grn.config import load_config
    from spark_grn.data import DatasetBundle, build_training_prior
    from spark_grn.training import score_candidate_edges
    from frozen_fit import fit
    from score_matched import compute_metrics

    need(a.device == "cpu" or torch.cuda.is_available(), "CUDA is unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    genes, rna, atac = features(m, t)
    split = load_fold(t)
    check_fold(t, split, len(genes))
    tr, va, te = (split[k] for k in PARTS)
    graph, weights = build_training_prior(tr, len(genes))
    actual = graph[:, graph[0] != graph[1]].numpy()[::-1].T
    need(np.array_equal(np.sort(key(actual, len(genes))), np.sort(key(tr[tr[:, 2] == 1], len(genes)))),
         "Training graph differs from frozen training positives")
    bundle = DatasetBundle(genes, torch.from_numpy(rna), None if atac is None else torch.from_numpy(atac),
                           graph, weights, tr, va, te)
    cfg = load_config(ROOT / t["config"])
    need(cfg.training.epochs == TRAINING["epochs"] and cfg.training.patience == TRAINING["patience"]
         and cfg.training.seed == t["seed"] and cfg.model.modality == t["modality"],
         f"Unexpected training configuration: {t['id']}")
    with sdpa_kernel(SDPBackend.MATH):
        model, selected = fit(bundle, cfg, dest, a.device)
        scores = score_candidate_edges(model, bundle, te[:, :2], a.device, cfg.training.batch_size)
    metrics, _ = compute_metrics(te, scores)
    np.save(dest / "test_scores.npy", scores, allow_pickle=False)
    result = dict(identity=ident, selected=selected, test_metrics=metrics,
                  runtime=dict(torch=str(torch.__version__), pyg=torch_geometric.__version__,
                               cuda=torch.version.cuda, device=(torch.cuda.get_device_name(0) if a.device != "cpu" else "cpu")))
    tmp = dest / "done.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest / "done.json")


def dispatch(a, rows, root):
    stop = Event()
    children = set()
    guard = Lock()
    done = 0

    def launch(t):
        dest = root / "runs" / t["id"]
        if stop.is_set():
            return
        if completed(dest, identity(t, a)) is not None:
            print(f"Skipping completed {t['id']}", flush=True)
            return
        if dest.exists():
            dest.rename(dest.with_name(f"{dest.name}_incomplete_{time_ns()}"))
        dest.mkdir(parents=True)
        cmd = [sys.executable, "-B", "-u", str(ROOT / "run_benchmarks.py"), "_fit",
               "--task", t["id"], "--out", str(root), "--device", a.device]
        with (dest / "run.log").open("w", encoding="utf-8") as log:
            with guard:
                if stop.is_set():
                    return
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                children.add(child)
            print(f"Starting {t['id']} (PID {child.pid})", flush=True)
            rc = child.wait()
            with guard:
                children.discard(child)
        if not stop.is_set():
            need(rc == 0 and completed(dest, identity(t, a)) is not None, f"Fold failed: {dest / 'run.log'}")

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        try:
            for group in group_tasks(rows):
                first = group[0]
                print(f"{first['feature']} {first['mode']}: folds {[t['fold'] for t in group]}", flush=True)
                for future in as_completed([pool.submit(launch, t) for t in group]):
                    future.result()
                    done += 1
                print(f"Completed or resumed {done}/{len(rows)} fits", flush=True)
        except BaseException:
            with guard:
                stop.set()
                active = tuple(children)
            for child in active:
                if child.poll() is None:
                    try:
                        child.terminate()
                    except ProcessLookupError:
                        pass
            for child in active:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise


def summarize(a, rows, root):
    records = []
    for t in rows:
        dest = root / "runs" / t["id"]
        m = completed(dest, identity(t, a))
        need(m is not None, f"Incomplete result: {dest}")
        records.append(dict(**{k: t[k] for k in ("id", "suite", "dataset", "network", "size", "mode", "fold", "modality")},
                            **m["selected"], **m["test_metrics"]))
    table = pd.DataFrame(records)
    dest = root / "tables"
    if a.task:
        dest = root / "tables_subset" / a.task
    elif a.suite or a.dataset or a.holdout:
        dest = root / "tables_subset" / (a.suite or "all") / (a.dataset or "all") / (a.holdout or "both")
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "By_Fold.csv", index=False)
    k = ["suite", "dataset", "network", "size", "mode"]
    groups = table.groupby(k, dropna=False)
    values = groups[list(METRICS)].mean()
    values.insert(0, "n_folds", groups.fold.nunique())
    values.to_csv(dest / "By_Condition.csv")
    values.reset_index().groupby(["suite", "mode"])[list(METRICS)].mean().to_csv(dest / "By_Suite.csv")
    print(f"Summarized {len(records)} fits: {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train", "summarize", "_fit"))
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--dataset")
    parser.add_argument("--holdout", choices=MODES)
    parser.add_argument("--task")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    path = ROOT / "manifest.json"
    m = load_json(path)
    need(m["training"] == TRAINING, "The benchmark protocol does not match the manifest.")
    rows = [t for t in m["tasks"] if (not a.suite or t["suite"] == a.suite)
            and (not a.dataset or t["dataset"] == a.dataset)
            and (not a.holdout or t["mode"] == MODES[a.holdout])
            and (not a.task or t["id"] == a.task)]
    need(bool(rows), "No task selected")
    root = (a.out or ROOT / "results").resolve()
    if a.command == "plan":
        for group in group_tasks(rows):
            print(group[0]["feature"], group[0]["mode"], "folds", [t["fold"] for t in group])
        print(f"{len(rows)} fits, up to {a.workers} folds per concurrent group. No fitting.")
    elif a.command == "_fit":
        need(len(rows) == 1 and a.out, "A worker requires one task and the output root")
        t = rows[0]
        fit_one(m, t, a, root / "runs" / t["id"], identity(t, a))
    elif a.command == "summarize":
        summarize(a, rows, root)
    else:
        root.mkdir(parents=True, exist_ok=True)
        lock = root / ".batch.lock"
        lock.mkdir()
        try:
            def terminate(signum, frame):
                raise KeyboardInterrupt()
            signal.signal(signal.SIGTERM, terminate)
            dispatch(a, rows, root)
            summarize(a, rows, root)
        finally:
            lock.rmdir()


if __name__ == "__main__":
    main()
