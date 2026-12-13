"""DeficitProp Client — Deficit-Proportional Allocation baseline.

Receives per-class generation counts (n_gen) from the server (pre-computed
globally via deficit-proportional allocation). Generates using DDPM or SD,
caches once per client, and replays every subsequent round.

Training loop: real + cached synthetic samples, replayed every round.
"""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Subset,
    TensorDataset,
)

from src.client.fedavg import FedAvgClient
from src.utils.constants import DATA_MEAN, DATA_SHAPE, DATA_STD, NUM_CLASSES


class DeficitPropClient(FedAvgClient):
    config_key = "deficit_prop"
    log_prefix = "DeficitProp"

    def __init__(self, **commons):
        super().__init__(**commons)
        self.class_num: int = NUM_CLASSES[self.args.dataset.name]
        self.targets_array: np.ndarray = np.array(self.dataset.targets)

        self._pipe = None
        self._ddpm = None

        self.do_augmentation: bool = False
        self._output_dir: str = "out"
        self._current_round: int = 0
        self._server_ngen: dict[int, int] = {}  # class_id → count from server

        self._preloaded_cache_dir: str | None = None

        # Synthetic Cache Replay: generated once per client, reused every round
        self._all_caches: dict[int, dict[int, torch.Tensor]] = {}

        dataset_name = self.args.dataset.name
        fl_shape = DATA_SHAPE[dataset_name]
        self._fl_c, self._fl_h, self._fl_w = fl_shape
        if dataset_name in DATA_MEAN:
            self._fl_mean = torch.tensor(DATA_MEAN[dataset_name]).view(-1, 1, 1)
            self._fl_std = torch.tensor(DATA_STD[dataset_name]).view(-1, 1, 1)
        else:
            self._fl_mean = None
            self._fl_std = None

    # ─── FL-bench protocol ────────────────────────────────────────────────

    def set_parameters(self, package: dict[str, Any]):
        super().set_parameters(package)
        self.do_augmentation = package.get("do_augmentation", False)
        self._output_dir = package.get("output_dir", "out")
        self._current_round = package.get("current_round", 0)
        self._server_ngen = package.get("n_gen", {})
        self._preloaded_cache_dir = package.get("preloaded_cache_dir", None)

    # ─── Main fit ─────────────────────────────────────────────────────────

    def fit(self):
        train_indices = np.array(self.trainset.indices)
        if len(train_indices) == 0:
            return

        cfg = getattr(self.args, self.config_key)
        use_aug = bool(int(getattr(cfg, "use_augmentation", 1)))
        active_classes = [c for c, n in self._server_ngen.items() if n > 0]
        should_augment = use_aug and self.do_augmentation and len(active_classes) > 0

        total_ngen = sum(self._server_ngen.values())
        print(
            f"  [{self.log_prefix} client {self.client_id}] "
            f"total_ngen={total_ngen} augment={should_augment}"
        )

        current_cache = self._all_caches.get(self.client_id, {})

        # Load from preloaded dir (skips generation entirely)
        if self._preloaded_cache_dir and self.client_id not in self._all_caches:
            loaded = self._load_cache_from_dir(self._preloaded_cache_dir)
            if loaded:
                self._all_caches[self.client_id] = loaded
                current_cache = loaded
                total = sum(v.shape[0] for v in loaded.values())
                print(
                    f"  [{self.log_prefix} cache] client={self.client_id} "
                    f"loaded {total} imgs from disk (skipping generation)"
                )

        if should_augment and len(current_cache) == 0:
            cache_was_empty = True
            syn_x, syn_y = self._do_generation(cfg)
            if syn_x is not None and len(syn_x) > 0:
                new_cache: dict[int, torch.Tensor] = {}
                for cls in syn_y.unique():
                    cls = int(cls)
                    mask = syn_y == cls
                    new_cache[cls] = syn_x[mask].cpu()
                self._all_caches[self.client_id] = new_cache
                current_cache = new_cache
        else:
            cache_was_empty = False

        if current_cache:
            n_cached = sum(v.shape[0] for v in current_cache.values())
            print(
                f"  [{self.log_prefix} cache] client={self.client_id} "
                f"status={'new_gen' if cache_was_empty else 'cache_hit'} "
                f"total_cached={n_cached}"
            )
            cache_x = torch.cat(list(current_cache.values()), dim=0)
            cache_y = torch.cat([
                torch.full((v.shape[0],), c, dtype=torch.long)
                for c, v in current_cache.items()
            ], dim=0)
            self._train_with_augmented(train_indices.tolist(), cache_x, cache_y)
        else:
            self._train_on_indices(train_indices.tolist())

    # ─── Generation ───────────────────────────────────────────────────────

    def _do_generation(self, cfg) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Generate synthetic images using server-provided n_gen counts."""
        use_ddpm = bool(int(getattr(cfg, "use_ddpm", 1)))
        if use_ddpm:
            self._ensure_ddpm(cfg)
        else:
            self._ensure_pipe()
            self._pipe = self._pipe.to(self.device)

        import torchvision
        from pathlib import Path

        save_images = bool(int(getattr(cfg, "save_generated_images", 1)))
        if save_images:
            img_dir = (
                Path(self._output_dir)
                / "generated"
                / f"round_{self._current_round:03d}"
                / f"client_{self.client_id}"
            )
            img_dir.mkdir(parents=True, exist_ok=True)

        all_imgs: list[torch.Tensor] = []
        all_labels: list[int] = []
        self.dataset.eval()

        for c, n_gen_c in self._server_ngen.items():
            if n_gen_c <= 0:
                continue

            if use_ddpm:
                generated = self._ddpm_generate(c, n_gen_c, cfg)
            else:
                generated = [self._txt2img(c, cfg) for _ in range(n_gen_c)]

            print(
                f"  [{self.log_prefix} aug] client={self.client_id} class={c} "
                f"n_gen={n_gen_c} backend={'ddpm' if use_ddpm else 'sd'}"
            )

            for i, img in enumerate(generated):
                if save_images:
                    torchvision.utils.save_image(img, img_dir / f"class{c:02d}_{i:04d}.png")
                all_imgs.append(self._sd_img_to_fl(img.unsqueeze(0)))
                all_labels.append(c)

        torch.cuda.empty_cache()
        self.dataset.train()

        if not all_imgs:
            return None, None
        return torch.cat(all_imgs, dim=0), torch.tensor(all_labels, dtype=torch.long)

    # ─── Local training ───────────────────────────────────────────────────

    def _train_on_indices(self, indices: list[int]):
        loader = DataLoader(
            Subset(self.dataset, indices=indices),
            batch_size=self.args.common.batch_size,
            shuffle=True,
        )
        self.model.train()
        self.dataset.train()
        for _ in range(self.local_epoch):
            for x, y in loader:
                if len(x) <= 1:
                    continue
                x, y = x.to(self.device), y.to(self.device)
                loss = self.criterion(self.model(x), y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

    def _train_with_augmented(
        self,
        real_indices: list[int],
        syn_x: torch.Tensor,
        syn_y: torch.Tensor,
    ):
        real_ds = Subset(self.dataset, indices=real_indices)
        syn_ds = TensorDataset(syn_x, syn_y)
        combined = ConcatDataset([real_ds, syn_ds])
        loader = DataLoader(combined, batch_size=self.args.common.batch_size, shuffle=True)
        self.model.train()
        self.dataset.train()
        for _ in range(self.local_epoch):
            for x, y in loader:
                if len(x) <= 1:
                    continue
                x, y = x.to(self.device), y.to(self.device)
                loss = self.criterion(self.model(x), y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

    # ─── DDPM pipeline ────────────────────────────────────────────────────

    def _ensure_ddpm(self, cfg):
        if self._ddpm is not None:
            return
        from src.utils.ddpm import ClassCondUnet, ClassCondGaussianDiffusion
        from ema_pytorch import EMA

        ckpt_path = getattr(cfg, "ddpm_model_path", None)
        if not ckpt_path:
            raise ValueError(f"[{self.log_prefix}] use_ddpm=1 but ddpm_model_path is not set.")
        sampling_steps = int(getattr(cfg, "ddpm_sampling_steps", 250))

        unet = ClassCondUnet(
            num_classes=self.class_num,
            cond_drop_prob=0.0,
            dim=64,
            dim_mults=(1, 2, 4, 8),
            flash_attn=False,
        )
        diffusion = ClassCondGaussianDiffusion(
            unet,
            image_size=32,
            timesteps=1000,
            sampling_timesteps=sampling_steps,
            objective="pred_v",
            ddim_sampling_eta=0.0,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "ema" in ckpt:
            ema = EMA(diffusion)
            ema.load_state_dict(ckpt["ema"])
            diffusion = ema.ema_model
        elif "model" in ckpt:
            diffusion.load_state_dict(ckpt["model"])
        else:
            diffusion.load_state_dict(ckpt)

        diffusion = diffusion.to(self.device)
        diffusion.eval()
        for p in diffusion.parameters():
            p.requires_grad_(False)

        self._ddpm = diffusion
        print(f"[{self.log_prefix}] DDPM loaded from {ckpt_path}  (steps={sampling_steps})")

    def _ddpm_generate(self, class_idx: int, n: int, cfg) -> list[torch.Tensor]:
        cond_scale = float(getattr(cfg, "ddpm_cond_scale", 3.0))
        chunk = int(getattr(cfg, "ddpm_batch_size", 64))
        imgs_out: list[torch.Tensor] = []
        remaining = n
        while remaining > 0:
            bs = min(remaining, chunk)
            classes = torch.full((bs,), class_idx, dtype=torch.long, device=self.device)
            with torch.no_grad():
                batch = self._ddpm.sample(classes=classes, cond_scale=cond_scale)
            imgs_out.extend(batch.cpu().unbind(0))
            remaining -= bs
        return imgs_out

    # ─── SD pipeline ─────────────────────────────────────────────────────

    def _ensure_pipe(self):
        if self._pipe is not None:
            return
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        _dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        cfg = getattr(self.args, self.config_key)
        self._pipe = StableDiffusionPipeline.from_pretrained(
            cfg.sd_model,
            torch_dtype=_dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        if "turbo" not in str(cfg.sd_model).lower():
            self._pipe.scheduler = DDIMScheduler.from_config(self._pipe.scheduler.config)
        lora_path = getattr(cfg, "lora_weights_path", None)
        if lora_path:
            from peft import PeftModel
            self._pipe.unet = PeftModel.from_pretrained(self._pipe.unet, lora_path)
            self._pipe.unet = self._pipe.unet.merge_and_unload()
        for p in self._pipe.vae.parameters():
            p.requires_grad_(False)
        for p in self._pipe.unet.parameters():
            p.requires_grad_(False)
        self._pipe.set_progress_bar_config(disable=True)

    def _txt2img(self, class_idx: int, cfg) -> torch.Tensor:
        from src.client.fedeas import FedEASClient

        # Build a proxy with the class-level prompt tables so _class_prompt works
        class _Proxy:
            args = self.args
            _DATASET_CLASS_NAMES = FedEASClient._DATASET_CLASS_NAMES
            _CIFAR10_CLASS_PROMPTS = FedEASClient._CIFAR10_CLASS_PROMPTS
            _CIFAR10_STYLE_SUFFIXES = FedEASClient._CIFAR10_STYLE_SUFFIXES
            _DATASET_PROMPT_TEMPLATES = FedEASClient._DATASET_PROMPT_TEMPLATES

        prompt = FedEASClient._class_prompt(_Proxy(), class_idx)
        negative_prompt = FedEASClient._NEGATIVE_PROMPT
        res = int(cfg.image_resolution)
        with torch.no_grad():
            out = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=int(cfg.num_inference_steps),
                guidance_scale=float(cfg.guidance_scale),
                height=res,
                width=res,
                output_type="pt",
            )
        return out.images[0].cpu()

    # ─── Image conversion ─────────────────────────────────────────────────

    def _sd_img_to_fl(self, img_01: torch.Tensor) -> torch.Tensor:
        """SD output [0,1] (N,3,H,W) → FL-normalised (N,C,fl_h,fl_w) on CPU."""
        imgs = img_01.float().cpu()
        if imgs.shape[2] != self._fl_h or imgs.shape[3] != self._fl_w:
            imgs = F.interpolate(
                imgs, size=(self._fl_h, self._fl_w), mode="bilinear", align_corners=False, antialias=True
            )
        if self._fl_c == 1:
            imgs = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
        if self._fl_mean is not None:
            mean = self._fl_mean.view(1, -1, 1, 1)
            std = self._fl_std.view(1, -1, 1, 1)
            imgs = (imgs - mean) / std
        return imgs

    def _load_cache_from_dir(self, cache_dir: str) -> dict[int, torch.Tensor] | None:
        """Load pre-generated images from a prior run's output directory."""
        from pathlib import Path
        from PIL import Image
        import torchvision.transforms.functional as TF

        gen_root = Path(cache_dir) / "generated"
        if not gen_root.exists():
            return None

        base = None
        for round_dir in sorted(gen_root.iterdir()):
            candidate = round_dir / f"client_{self.client_id}"
            if candidate.exists() and any(candidate.glob("class*.png")):
                base = candidate
                break

        if base is None:
            return None

        per_class: dict[int, list[torch.Tensor]] = {}
        for img_path in sorted(base.glob("class*.png")):
            cls = int(img_path.stem.split("_")[0].replace("class", ""))
            img = TF.to_tensor(Image.open(img_path).convert("RGB"))
            fl_img = self._sd_img_to_fl(img.unsqueeze(0))
            per_class.setdefault(cls, []).append(fl_img)

        if not per_class:
            return None

        return {cls: torch.cat(tensors, dim=0) for cls, tensors in per_class.items()}
