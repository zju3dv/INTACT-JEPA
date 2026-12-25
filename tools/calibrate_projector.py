"""Recompute the projector BatchNorm mean for a single-task checkpoint.

From the repository root, with the training dataset available, run
python -m tools.calibrate_projector RUN/weights_epoch_1.pt NEW_RUN --batches 10

The input run supplies train_config.yaml and config.json. The new directory
contains a separate checkpoint and its config for the standard evaluator.
"""

from __future__ import annotations

import argparse
import shutil
from itertools import islice
from pathlib import Path

import torch


@torch.no_grad()
def calibrate_projector_mean(model, train_loader, batches: int) -> int:
    """Update only the projector mean on a freshly loaded FP32 evaluation model."""
    if batches < 1:
        raise ValueError("batches must be positive")
    bn = model.projector.net[1]
    if not isinstance(bn, torch.nn.BatchNorm1d) or bn.running_mean is None:
        raise ValueError("Expected a projector with tracked BatchNorm1d statistics")
    device = bn.running_mean.device
    total = torch.zeros_like(bn.running_mean, dtype=torch.float64)
    count = 0

    def accumulate(module, inputs):
        nonlocal count
        x = inputs[0]
        total.add_(x.sum(dim=0, dtype=total.dtype))
        count += x.shape[0]

    # Training-mode BatchNorm would also change the variance and batch counter.
    handle = bn.register_forward_pre_hook(accumulate)
    try:
        with torch.autocast(device.type, enabled=False):
            for batch in islice(train_loader, batches):
                model.encode({"pixels": batch["pixels"].to(device)})
    finally:
        handle.remove()
    if not count or not torch.isfinite(total).all():
        raise ValueError("Expected finite projector inputs from the training split")
    bn.running_mean.copy_(total / count)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--batches", type=int, default=10)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output_dir must be a new directory")
    if args.batches < 1:
        parser.error("--batches must be positive")

    from omegaconf import OmegaConf

    from sdpa_policy import sdpa_kernel_context
    from train import build_dataloaders, build_dataset, build_model

    run = args.checkpoint.parent
    cfg = OmegaConf.load(run / "train_config.yaml")
    cfg.init_weights_path = str(args.checkpoint)
    train_loader, _ = build_dataloaders(cfg, build_dataset(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).float().to(device).eval()
    with sdpa_kernel_context(cfg.sdpa_backend):
        count = calibrate_projector_mean(model, train_loader, args.batches)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(run / "config.json", args.output_dir / "config.json")
    output = args.output_dir / args.checkpoint.name
    torch.save(model.cpu().state_dict(), output)
    print(f"Calibrated projector mean on {count} training frames. Saved {output}")


if __name__ == "__main__":
    main()
