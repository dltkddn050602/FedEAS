"""Train the class-conditional DDPM used as the FedEAS generator.

Architecture: Unet(dim=64, dim_mults=(1, 2, 4, 8)), image_size=32,
1000 diffusion steps, 250 DDIM sampling steps, classifier-free guidance
(cond_drop_prob=0.1). The same setup is used for CIFAR-10 and CIFAR-100.

The generator is trained centrally on the full training split, once, before
federated training starts.

Usage (from the repository root):
    python scripts/train_ddpm.py --dataset cifar10
    python scripts/train_ddpm.py --dataset cifar100 --steps 300000 --batch_size 128

Outputs:
    checkpoints/ddpm/<dataset>/step_XXXXXXX.pt   (resumable, every 10k steps)
    checkpoints/ddpm/<dataset>/samples_*.png     (one sample per class)
    checkpoints/ddpm/<dataset>.pt                (final weights, used by FL runs)
"""

import argparse
import math
import os
from pathlib import Path

import sys

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.utils import save_image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.ddpm import ClassCondUnet, ClassCondGaussianDiffusion

# ── config ────────────────────────────────────────────────────────────────────

DATASETS = {
    "cifar10": (torchvision.datasets.CIFAR10, 10),
    "cifar100": (torchvision.datasets.CIFAR100, 100),
}
IMAGE_SIZE  = 32
CHANNELS    = 3

# Unet
DIM       = 64
DIM_MULTS = (1, 2, 4, 8)

# Diffusion
TIMESTEPS          = 1000
SAMPLING_TIMESTEPS = 250   # DDIM

# Optimiser
LR          = 2e-4
WARMUP_STEPS = 2000        # linear warmup

# Checkpointing / logging
CKPT_ROOT  = Path("checkpoints") / "ddpm"
LOG_EVERY  = 500
CKPT_EVERY = 10_000
VIS_EVERY  = 10_000

# ── helpers ───────────────────────────────────────────────────────────────────

def build_model(num_classes, device):
    unet = ClassCondUnet(
        num_classes=num_classes,
        cond_drop_prob=0.1,
        dim=DIM,
        dim_mults=DIM_MULTS,
        channels=CHANNELS,
        flash_attn=False,
    )
    diffusion = ClassCondGaussianDiffusion(
        unet,
        image_size=IMAGE_SIZE,
        timesteps=TIMESTEPS,
        sampling_timesteps=SAMPLING_TIMESTEPS,
    ).to(device)
    return diffusion


def build_dataloader(dataset: str, batch_size: int):
    transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    ds_cls, _ = DATASETS[dataset]
    ds = ds_cls(
        root="data", train=True, download=True, transform=transform
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )


def lr_lambda(step: int) -> float:
    """Linear warmup then constant."""
    if step < WARMUP_STEPS:
        return step / max(1, WARMUP_STEPS)
    return 1.0


@torch.inference_mode()
def visualise(diffusion, num_classes: int, ckpt_dir: Path, step: int, device):
    """Sample one image per class and save as a grid."""
    classes = torch.arange(num_classes, device=device)
    samples = diffusion.sample(classes=classes, cond_scale=3.0)
    path = ckpt_dir / f"samples_step{step:07d}.png"
    save_image(samples, path, nrow=10)
    print(f"  [sample] saved {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    type=str, default="cifar10", choices=sorted(DATASETS))
    parser.add_argument("--steps",      type=int, default=300_000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--resume",     type=str, default=None,
                        help="Path to a checkpoint .pt file to resume from")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, num_classes = DATASETS[args.dataset]
    ckpt_dir = CKPT_ROOT / args.dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── model ──────────────────────────────────────────────────────────────
    diffusion = build_model(num_classes, device)
    n_params = sum(p.numel() for p in diffusion.parameters()) / 1e6
    print(f"Model params: {n_params:.1f}M")

    # ── optimiser ──────────────────────────────────────────────────────────
    opt = torch.optim.Adam(diffusion.parameters(), lr=LR, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        diffusion.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt["step"]
        print(f"  [resume] loaded {args.resume}  (step {start_step})")

    # ── data ───────────────────────────────────────────────────────────────
    loader = build_dataloader(args.dataset, args.batch_size)
    data_iter = iter(loader)

    print(f"Training for {args.steps} steps  (batch={args.batch_size})")

    loss_acc = 0.0
    for step in range(start_step + 1, args.steps + 1):
        # infinite data loop
        try:
            imgs, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            imgs, labels = next(data_iter)

        imgs   = imgs.to(device)
        labels = labels.to(device)

        loss = diffusion(imgs, classes=labels)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        opt.step()
        # only advance scheduler during warmup
        if step <= WARMUP_STEPS:
            scheduler.step()

        loss_acc += loss.item()

        if step % LOG_EVERY == 0:
            avg_loss = loss_acc / LOG_EVERY
            cur_lr   = opt.param_groups[0]["lr"]
            print(f"step {step:7d} / {args.steps}  "
                  f"loss={avg_loss:.4f}  lr={cur_lr:.2e}")
            loss_acc = 0.0

        if step % CKPT_EVERY == 0:
            path = ckpt_dir / f"step_{step:07d}.pt"
            torch.save({
                "step":      step,
                "model":     diffusion.state_dict(),
                "opt":       opt.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, path)
            print(f"  [ckpt] saved {path}")
            visualise(diffusion, num_classes, ckpt_dir, step, device)

    # ── final save ─────────────────────────────────────────────────────────
    # Weights only; this is the file passed as `<method>.ddpm_model_path`.
    final_path = CKPT_ROOT / f"{args.dataset}.pt"
    torch.save({"step": args.steps, "model": diffusion.state_dict()}, final_path)
    print(f"Done. Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
