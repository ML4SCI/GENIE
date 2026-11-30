"""Single entry point: train / validate / test every model on the simplicial jet data.

Examples:
  # Phase-0 gate: must reach ~100% train accuracy, otherwise the pipeline is broken
  python train_simplicial.py --model sccnn --overfit 256 --epochs 60 --lr 3e-3
  # real run from a config file (CLI flags override the file)
  python train_simplicial.py --config configs/sccnn.yaml --test
  # ablations
  python train_simplicial.py --model sccnn --features random
  python train_simplicial.py --model sccnn --ranks 0,1

Outputs in --out:  <tag>.jsonl (config + one line per epoch), <tag>.pt (best val-AUC
weights), <tag>_summary.json (best epoch, val and, with --test, test metrics).
No exception is ever swallowed: a bad jet crashes the run loudly.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from simplicial_jets.data import SimplicialJetDataset, collate, compute_stats
from simplicial_jets.metrics import summarize
from simplicial_jets.models import build_model

MODELS = ["logreg", "deepsets", "scnn", "sccnn"]


def run_epoch(model, loader, opt=None, sched=None, device="cpu"):
    train = opt is not None
    model.train(train)
    losses, ys, outs = [], [], []
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    with torch.set_grad_enabled(train):
        for b in loader:
            b = b.to(device)
            logit = model(b)
            # weighted mean; weights are 1 unless the dataset provides them (ATLAS training_weights)
            loss = (lossf(logit, b.y) * b.w).sum() / b.w.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss on jets {b.jet_id[:8].tolist()}...")
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
            losses.append(loss.item() * b.num_jets)
            ys.append(b.y.cpu().numpy())
            outs.append(logit.detach().cpu().numpy())
    y, o = np.concatenate(ys), np.concatenate(outs)
    m = summarize(y, o)
    m["loss"] = float(np.sum(losses) / len(y))
    return m


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None, help="YAML or JSON file with any of the flags below")
    known, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(parents=[pre])
    p.add_argument("--data", default="data_simplicial/r0.2")
    p.add_argument("--model", default="sccnn", choices=MODELS)
    p.add_argument("--features", default="physics", choices=["physics", "random"])
    p.add_argument("--ranks", default="0,1,2", help="simplex ranks used by scnn/sccnn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5, help="early stop after N epochs w/o val-AUC gain (0=off)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--K", type=int, default=None, help="Chebyshev order (default: scnn 3, sccnn 2)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--overfit", type=int, default=0, help="train+eval on first N train jets, no regularisation")
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--test", action="store_true", help="after training, evaluate best checkpoint on test.npz once")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (collate runs there)")
    p.add_argument("--device", default="auto", help="auto|cpu|cuda (MPS lacks the sparse ops used)")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    p.add_argument("--out", default="runs")
    if known.config:
        with open(known.config) as f:
            if known.config.endswith((".yaml", ".yml")):
                import yaml
                cfg = yaml.safe_load(f)
            else:
                cfg = json.load(f)
        valid = {a.dest for a in p._actions}
        bad = set(k.replace("-", "_") for k in cfg) - valid
        if bad:
            raise ValueError(f"unknown config keys: {sorted(bad)}")
        p.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
    a = p.parse_args(argv)
    if a.K is None:
        a.K = 3 if a.model == "scnn" else 2
    return a


def make_loader(ds, a, shuffle):
    kw = dict(collate_fn=collate, batch_size=a.batch_size, shuffle=shuffle, num_workers=a.workers)
    if a.workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, **kw)


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    train_arr = dict(np.load(os.path.join(a.data, "train.npz")))
    stats = compute_stats(train_arr)  # standardisation from the TRAIN split only
    n_train = len(train_arr["y"])
    if a.overfit:
        idx = np.arange(min(a.overfit, n_train))
        tr = SimplicialJetDataset(train_arr, stats, a.features, idx)
        va = SimplicialJetDataset(train_arr, stats, a.features, idx)
    else:
        idx = np.arange(min(a.max_train, n_train)) if a.max_train else None
        tr = SimplicialJetDataset(train_arr, stats, a.features, idx)
        va = SimplicialJetDataset(os.path.join(a.data, "val.npz"), stats, a.features)
    sig_frac = float(np.mean(train_arr["y"][tr.idx]))
    if not 0.2 < sig_frac < 0.8:
        print(f"WARNING: unbalanced classes (signal fraction {sig_frac:.2f}); consider pos_weight")

    tl, vl = make_loader(tr, a, True), make_loader(va, a, False)
    ranks = tuple(int(r) for r in a.ranks.split(","))
    model = build_model(a.model, hidden=a.hidden, layers=a.layers, K=a.K, ranks=ranks,
                        dropout=0.0 if a.overfit else a.dropout).to(device)
    if a.overfit:  # remove regularisation: we want memorisation
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=0.0 if a.overfit else a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                                steps_per_epoch=len(tl))

    tag = f"{a.model}_{a.features}" \
          + (f"_r{a.ranks.replace(',', '')}" if a.model in ("scnn", "sccnn") else "") \
          + (f"_overfit{a.overfit}" if a.overfit else "")
    os.makedirs(a.out, exist_ok=True)
    log_path, ckpt = os.path.join(a.out, tag + ".jsonl"), os.path.join(a.out, tag + ".pt")
    print(f"[{tag}] train={len(tr)} val={len(va)} signal_frac={sig_frac:.3f} "
          f"params={n_params} device={device} -> {log_path}", flush=True)
    best, best_ep, hist = -1.0, 0, []
    with open(log_path, "w") as log:
        log.write(json.dumps({"config": vars(a), "params": n_params, "device": device}) + "\n")
        for ep in range(1, a.epochs + 1):
            t = time.time()
            trm = run_epoch(model, tl, opt, sched, device)
            vam = run_epoch(model, vl, device=device)
            rec = dict(epoch=ep, sec=round(time.time() - t, 1), lr=float(f"{sched.get_last_lr()[0]:.3g}"),
                       **{f"train_{k}": round(v, 4) for k, v in trm.items()},
                       **{f"val_{k}": round(v, 4) for k, v in vam.items()})
            hist.append(rec)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(" ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
            if vam["auc"] > best:
                best, best_ep = vam["auc"], ep
                torch.save(model.state_dict(), ckpt)
            elif a.patience and not a.overfit and ep - best_ep >= a.patience:  # overfit runs must finish
                print(f"early stop: no val-AUC gain for {a.patience} epochs")
                break

    summary = dict(tag=tag, params=n_params, best_epoch=best_ep,
                   best_val={k[4:]: v for k, v in hist[best_ep - 1].items() if k.startswith("val_")})
    if a.test:
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        te = SimplicialJetDataset(os.path.join(a.data, "test.npz"), stats, a.features)
        summary["test"] = {k: round(v, 4) for k, v in run_epoch(model, make_loader(te, a, False),
                                                                device=device).items()}
        summary["n_test"] = len(te)
        print("TEST", json.dumps(summary["test"]))
    with open(os.path.join(a.out, tag + "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return hist, summary


if __name__ == "__main__":
    main()
