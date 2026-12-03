"""The baseline: a minimal transformer that learns to pick the ninth panel.

It reads the same structured panels the rule learner reads (not pixels), so the two are
compared on reasoning, not on perception. Each panel becomes one token of numeric
features. For each of the eight candidates the model reads the nine-token grid with that
candidate in place and gives it a score; training is cross-entropy over the eight.

Defaults match the original demo: 1 layer, 4 heads, width 32 (about 9k weights), 900
gradient steps on 3,000 puzzles, on the CPU.

Run as a module it trains and prints one JSON object per line (progress, then the
result), which is how the demo server runs it in a child process:

    python -m openraven.transformer --data DIR --seed 7
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .model import LAYOUTS, Panel, Puzzle

_LAYOUT_INDEX = {name: i for i, name in enumerate(LAYOUTS)}
COMP_FEATS = 17  # present, count, 9 place bits, then (value, mixed) for kind, size, shade
FEATS = 2 * COMP_FEATS + len(LAYOUTS)


def panel_features(panel: Panel, layout: str) -> np.ndarray:
    f = np.zeros(FEATS, np.float32)
    for ci, c in enumerate(panel[:2]):
        o = ci * COMP_FEATS
        f[o] = 1.0
        f[o + 1] = len(c.entities) / 9.0
        for e in c.entities:
            f[o + 2 + e.slot] = 1.0
        for j, (attr, top) in enumerate((("kind", 4), ("size", 5), ("shade", 9))):
            vals = [getattr(e, attr) for e in c.entities]
            f[o + 11 + 2 * j] = (sum(vals) / len(vals)) / top if vals else 0.0
            f[o + 12 + 2 * j] = float(len(set(vals)) > 1)
    f[2 * COMP_FEATS + _LAYOUT_INDEX[layout]] = 1.0
    return f


def featurize(puzzles: Sequence[Puzzle]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([np.stack([panel_features(p, q.layout) for p in q.panels]) for q in puzzles])
    y = np.array([q.target for q in puzzles], np.int64)
    return x, y


@dataclass
class Config:
    layers: int = 1
    heads: int = 4
    width: int = 32
    ff: int = 48
    steps: int = 900
    batch: int = 64
    lr: float = 3e-3
    threads: int = 4
    seed: int = 0


def build(cfg: Config):
    import torch
    from torch import nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(FEATS, cfg.width)
            self.pos = nn.Parameter(torch.zeros(9, cfg.width))
            layer = nn.TransformerEncoderLayer(cfg.width, cfg.heads, cfg.ff, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.out = nn.Linear(cfg.width, 1)

        def forward(self, x):  # x: (B, 16, FEATS) -> scores (B, 8)
            b = x.shape[0]
            ctx = x[:, :8].unsqueeze(1).expand(b, 8, 8, x.shape[-1])
            grids = torch.cat([ctx, x[:, 8:].unsqueeze(2)], dim=2)  # (B, 8, 9, FEATS)
            h = self.inp(grids) + self.pos
            h = self.enc(h.reshape(b * 8, 9, -1)).reshape(b, 8, 9, -1)
            return self.out(h.mean(2)).squeeze(-1)

    return Scorer()


def train(x: np.ndarray, y: np.ndarray, cfg: Config, report: Optional[Callable[[int, float], None]] = None):
    import torch

    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    model = build(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    gen = torch.Generator().manual_seed(cfg.seed)
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, len(xt), (cfg.batch,), generator=gen)
        loss = torch.nn.functional.cross_entropy(model(xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if report:
            report(step, float(loss))
    return model


def predict(model, x: np.ndarray) -> list[int]:
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(x)).argmax(1).tolist()


def params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- the job the demo runs


def run_job(train_set: Sequence[Puzzle], evals: dict[str, Sequence[Puzzle]], cfg: Config, emit: Callable[[dict], None]) -> dict:
    t_wall, t_cpu = time.time(), time.process_time()
    emit({"phase": "reading the puzzles", "step": 0, "steps": cfg.steps, "elapsed": 0.0})
    x, y = featurize(train_set)
    started = time.time()

    def report(step: int, loss: float) -> None:
        if step % 10 == 0 or step == cfg.steps:
            emit({"phase": "training the transformer", "step": step, "steps": cfg.steps, "loss": round(loss, 4),
                  "elapsed": round(time.time() - t_wall, 2), "cpu": round(time.process_time() - t_cpu, 2)})

    model = train(x, y, cfg, report)
    fit_seconds = time.time() - started
    cpu_seconds = time.process_time() - t_cpu
    answers, correct = {}, {}
    for name, ps in evals.items():
        ex, ey = featurize(ps)
        answers[name] = predict(model, ex)
        correct[name] = int(sum(int(a == b) for a, b in zip(answers[name], ey.tolist())))
    return {"puzzles": len(train_set), "steps": cfg.steps, "params": params(model), "fit_seconds": round(fit_seconds, 2),
            "cpu_seconds": round(cpu_seconds, 2), "answers": answers, "correct": correct}


def main(argv: Optional[list[str]] = None) -> None:
    from .demo import DemoSet, open_source

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="a RAVEN-format dataset directory (default: generate puzzles)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    src = open_source(args.data)
    demo = DemoSet.build(src, args.seed)
    cfg = Config(seed=args.seed, threads=args.threads)

    def emit(d: dict) -> None:
        sys.stdout.write(json.dumps(d) + "\n")
        sys.stdout.flush()

    result = run_job(demo.transformer_train(src), {"test": demo.test, "control": demo.control}, cfg, emit)
    emit({"result": result})


if __name__ == "__main__":
    main()
