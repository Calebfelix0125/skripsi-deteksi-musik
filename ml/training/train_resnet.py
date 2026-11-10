"""Training loop ResNet-18. Bobot terbaik dipilih pada TRACK-LEVEL macro-F1 validasi."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config.schema import AggregationConfig, ResNetConfig
from ml.evaluation.aggregator import to_track_level
from ml.evaluation.metrics import track_metrics
from ml.models.resnet_model import ResNetDetector


def _loader(ds, batch_size, shuffle, seed, num_workers: int = 0):
    """num_workers > 0 membaca log-mel secara paralel. Urutan batch tetap sama
    berapa pun num_workers-nya (generator acak di proses utama)."""
    import torch
    from torch.utils.data import DataLoader

    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=g,
                      persistent_workers=num_workers > 0,
                      pin_memory=num_workers > 0)


def _optimizer(cfg: ResNetConfig, groups):
    """Semua optimizer menerima `weight_decay` sebagai penalti L2 yang sama;
    argumen lain dibiarkan default PyTorch (mis. SGD tanpa momentum)."""
    import torch

    kelas = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop,
             "sgd": torch.optim.SGD, "adagrad": torch.optim.Adagrad}[cfg.optimizer]
    return kelas(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _validate(det, loader, meta: pd.DataFrame, agg: AggregationConfig) -> tuple[float, pd.DataFrame]:
    import torch

    det.net.eval()
    ids, probs, ys = [], [], []
    with torch.no_grad():
        for xb, yb, idb in loader:
            p = torch.sigmoid(det.net(xb.to(det.device))).squeeze(-1).cpu().numpy()
            probs.append(p); ys.append(yb.numpy()); ids.extend(idb)
    seg = pd.DataFrame({"unique_id": ids, "prob": np.concatenate(probs),
                        "y_true": np.concatenate(ys).astype(int)})
    seg = seg.merge(meta[["unique_id", "group_id", "generator_family", "conditioning"]],
                    on="unique_id", how="left")
    trk = to_track_level(seg, agg)
    return track_metrics(trk)["macro_f1"], trk


def train_resnet(train_ds, val_ds, val_meta: pd.DataFrame, cfg: ResNetConfig,
                 agg: AggregationConfig, device: str = "cpu",
                 num_workers: int = 0, checkpoint: str | None = None,
                 kunci: str = "") -> tuple[ResNetDetector, dict]:
    """`checkpoint`: path berkas checkpoint per-epoch. Kalau berkas itu ada dan
    `kunci`-nya sama (split + config sama), training DILANJUTKAN dari epoch
    berikutnya dengan state model, optimizer, early stopping, dan urutan acak
    batch yang sama persis -- hasil akhirnya identik dengan run yang tidak
    pernah terhenti. Epoch yang sedang berjalan saat terhenti diulang.

    Tanpa LR scheduler: learning rate konstan sepanjang training.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(cfg.seed)
    det = ResNetDetector(cfg, device).build()

    head = [p for n, p in det.net.named_parameters() if n.startswith("fc.")]
    body = [p for n, p in det.net.named_parameters() if not n.startswith("fc.")]

    opt = _optimizer(cfg, [{"params": body, "lr": cfg.lr * cfg.backbone_lr_mult},
                           {"params": head, "lr": cfg.lr}])

    lossf = nn.BCEWithLogitsLoss()

    tl = _loader(train_ds, cfg.batch_size, True, cfg.seed, num_workers)
    vl = _loader(val_ds, cfg.batch_size, False, cfg.seed, num_workers)

    best, best_state, patience, history = -np.inf, None, 0, []
    mulai = 0
    if checkpoint and Path(checkpoint).exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck.get("kunci") != kunci:
            raise SystemExit(
                f"Checkpoint {checkpoint} dibuat dengan split/config yang BERBEDA.\n"
                "Jalankan dengan --mulai-ulang untuk membuang checkpoint itu.")
        if "sched" in ck:
            # LR-nya sudah diturunkan cosine -> melanjutkannya mencampur dua jadwal LR.
            raise SystemExit(
                f"Checkpoint {checkpoint} dibuat DENGAN LR scheduler (cosine).\n"
                "Jalankan dengan --mulai-ulang untuk membuang checkpoint itu.")
        det.net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        best, best_state, patience, history = ck["best"], ck["best_state"], ck["patience"], ck["history"]
        tl.generator.set_state(ck["gen"]); torch.set_rng_state(ck["rng"])
        mulai = ck["epoch"] + 1
        print(f"  MELANJUTKAN dari checkpoint: {mulai} epoch sudah selesai, "
              f"val terbaik {best:.4f}, patience {patience}/{cfg.early_stopping_patience}", flush=True)
        if patience >= cfg.early_stopping_patience:
            mulai = cfg.max_epochs                     # early stopping sudah tercapai
    for epoch in range(mulai, cfg.max_epochs):
        t_mulai = time.time()
        det.net.train()
        losses = []
        n_batch = len(tl)
        tiap = max(1, n_batch // 50)             
        for b, (xb, yb, _) in enumerate(tl, 1):
            opt.zero_grad()
            out = det.net(xb.to(device)).squeeze(-1)
            loss = lossf(out, yb.to(device))
            loss.backward(); opt.step()
            losses.append(float(loss.item()))
            if b % tiap == 0 or b == n_batch:
                el = time.time() - t_mulai
                print(f"    epoch {epoch + 1} batch {b:,}/{n_batch:,}  loss={np.mean(losses[-tiap:]):.4f}  "
                      f"{el / 60:.1f} menit  (sisa epoch ini ~{el / b * (n_batch - b) / 60:.0f} menit)",
                      flush=True)
        score, _ = _validate(det, vl, val_meta, agg)
        durasi = time.time() - t_mulai
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_track_macro_f1": score, "detik": round(durasi, 1)})
        sisa = (cfg.max_epochs - epoch - 1) * durasi / 60
        print(f"  epoch {epoch + 1}/{cfg.max_epochs}  loss={np.mean(losses):.4f}  "
              f"val_track_macro_f1={score:.4f}  {durasi:.0f}s  "
              f"(sisa maks ~{sisa:.0f} menit)", flush=True)
        if score > best:
            best, patience = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in det.net.state_dict().items()}
        else:
            patience += 1
        if checkpoint:
            tmp = f"{checkpoint}.tmp"
            torch.save({"kunci": kunci, "epoch": epoch, "model": det.net.state_dict(),
                        "opt": opt.state_dict(), "best": best,
                        "best_state": best_state, "patience": patience, "history": history,
                        "gen": tl.generator.get_state(), "rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, checkpoint)              # atomik: tidak pernah setengah tertulis
        if patience >= cfg.early_stopping_patience:
            break
    if best_state is not None:
        det.net.load_state_dict(best_state)
    return det, {"best_val_track_macro_f1": float(best), "history": history}
