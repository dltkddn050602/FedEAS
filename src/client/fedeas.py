"""FedEAS client: Entropy-Adaptive Synthesis.

Each client decides how much to generate, and for which classes, from its own
label distribution only.

1. Entropy-adaptive per-class budget
       aug_cap_k = floor(n_bar_k^gamma * (1 - H_tilde_k) * beta)
   where n_bar_k = N_k / C, H_tilde_k is the normalized label entropy of
   client k, gamma = ``size_exponent`` (0.5 by default) and beta = ``beta``.

2. Where the samples go (per class c with local count n_c)
       n_c == 0          -> generate aug_cap samples       (missing class)
       0 < n_c <= cap    -> generate aug_cap - n_c samples (scarce class)
       n_c > cap         -> generate nothing               (minimal generation)

3. Synthetic cache replay
   Samples are generated once, the first time the client is selected in an
   augmentation round, cached per client, and replayed with the real data
   every round afterwards.

The total generation budget therefore follows from the per-client budgets
rather than being fixed in advance.

Backends: class-conditional DDPM (``use_ddpm=1``, used in the paper) or
Stable Diffusion (``use_ddpm=0``; optional img2img from local samples and
optional LGGP budget redistribution, both disabled in the paper).
"""

import math
import random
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


class FedEASClient(FedAvgClient):

    def __init__(self, **commons):
        super().__init__(**commons)
        self.class_num: int = NUM_CLASSES[self.args.dataset.name]
        self.targets_array: np.ndarray = np.array(self.dataset.targets)

        # SD pipeline (lazy load)
        self._pipe = None
        self._img2img_pipe = None
        # DDPM pipeline (lazy load, used when use_ddpm=1)
        self._ddpm = None

        # Server flags
        self.do_augmentation: bool = False
        self._output_dir: str = "out"
        self._current_round: int = 0
        self.conf_ema: np.ndarray | None = None  # LGGP confusion EMA from server
        self._preloaded_cache_dir: str | None = None  # path to prior run output dir

        # Synthetic Cache Replay: generated once per client, reused every round.
        # FL-bench serial mode reuses ONE worker object for ALL client IDs (set via
        # set_parameters each call), so the cache must be keyed by client_id to
        # survive across rounds without being clobbered when the worker switches IDs.
        self._all_caches: dict[int, dict[int, torch.Tensor]] = {}
        # {client_id: {class_id: Tensor(N, C, H, W)}}

        # Dataset normalisation stats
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
        self.conf_ema = package.get("conf_ema", None)  # np.ndarray broadcasted by server
        self._preloaded_cache_dir = package.get("preloaded_cache_dir", None)

    # ─── Main fit ─────────────────────────────────────────────────────────

    def fit(self):
        train_indices = np.array(self.trainset.indices)
        if len(train_indices) == 0:
            return

        targets = self.targets_array[train_indices]
        cfg = self.args.fedeas
        counts = np.bincount(targets, minlength=self.class_num)

        n_total = len(train_indices)
        n_bar = n_total / self.class_num  # float

        empty_classes = [c for c in range(self.class_num) if counts[c] == 0]
        scarce_classes = [c for c in range(self.class_num) if 1 <= counts[c] < n_bar]

        rho_k = (len(empty_classes) + len(scarce_classes)) / self.class_num
        rho_min = float(getattr(cfg, "rho_min", 0.5))
        use_aug = bool(int(getattr(cfg, "use_augmentation", 1)))

        should_augment = use_aug and self.do_augmentation and rho_k >= rho_min

        # ── Entropy-Adaptive Budget ────────────────────────────────────────
        # Compute aug_cap = floor(n_bar^gamma * (1 - H_tilde_k) * beta).
        # gamma=0.5 reproduces the original sqrt(n_bar) rule.
        probs = counts / max(counts.sum(), 1)
        H_k = -sum(p * math.log(p + 1e-9) for p in probs if p > 0)
        norm_H = H_k / math.log(self.class_num)  # H_tilde in [0, 1]
        beta = float(getattr(cfg, "beta", 4.0))
        size_exponent = float(getattr(cfg, "size_exponent", 0.5))
        size_factor = n_bar ** size_exponent
        aug_cap = max(1, math.floor(size_factor * (1.0 - norm_H) * beta))

        print(
            f"  [FedEAS client {self.client_id}] n_bar={n_bar:.1f} "
            f"norm_H={norm_H:.3f} beta={beta} size_exp={size_exponent} aug_cap={aug_cap} "
            f"empty={empty_classes} scarce={scarce_classes} "
            f"rho_k={rho_k:.2f} augment={should_augment}"
        )

        # Fetch this client's personal cache (empty dict if never generated)
        current_cache = self._all_caches.get(self.client_id, {})

        # Try loading from preloaded cache dir (skips DDPM generation entirely)
        if self._preloaded_cache_dir and self.client_id not in self._all_caches:
            loaded = self._load_cache_from_dir(self._preloaded_cache_dir)
            if loaded:
                self._all_caches[self.client_id] = loaded
                current_cache = loaded
                total = sum(v.shape[0] for v in loaded.values())
                print(
                    f"  [FedEAS cache] client={self.client_id} "
                    f"loaded {total} imgs from disk (skipping generation)"
                )

        if should_augment:
            cache_was_empty = len(current_cache) == 0
            if cache_was_empty:
                # Generate once on first aug trigger; replay every round thereafter
                syn_x, syn_y = self._do_augmentation(
                    scarce_classes, empty_classes,
                    train_indices, targets, counts,
                    aug_cap, n_bar, cfg,
                )
                if syn_x is not None and len(syn_x) > 0:
                    new_cache: dict[int, torch.Tensor] = {}
                    for cls in syn_y.unique():
                        cls = int(cls)
                        mask = syn_y == cls
                        new_cache[cls] = syn_x[mask].cpu()
                    self._all_caches[self.client_id] = new_cache
                    current_cache = new_cache
            # Log cache status
            n_cached_classes = len(current_cache)
            total_cached = sum(v.shape[0] for v in current_cache.values())
            print(
                f"  [FedEAS cache] client={self.client_id} "
                f"status={'new_gen' if cache_was_empty else 'cache_hit'} "
                f"n_cached_classes={n_cached_classes} "
                f"total_cached_imgs={total_cached}"
            )

        # Train with real data + cache every round (cache empty before first aug trigger)
        if current_cache:
            cache_x = torch.cat(list(current_cache.values()), dim=0)
            cache_y = torch.cat([
                torch.full((v.shape[0],), c, dtype=torch.long)
                for c, v in current_cache.items()
            ], dim=0)
            self._train_with_augmented(train_indices.tolist(), cache_x, cache_y)
        else:
            self._train_on_indices(train_indices.tolist())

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
        """1:1 real/synthetic weighted training."""
        real_ds = Subset(self.dataset, indices=real_indices)
        syn_ds = TensorDataset(syn_x, syn_y)
        combined = ConcatDataset([real_ds, syn_ds])

        loader = DataLoader(
            combined,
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

    # ─── Core augmentation logic ──────────────────────────────────────────

    # ─── Phase 2.5: LGGP budget redistribution ────────────────────────────

    @staticmethod
    def _apply_lggp(
        n_gen: dict[int, int],
        conf_ema: np.ndarray,
        deficient_classes: list[int],
    ) -> dict[int, int]:
        """Redistribute total generation budget proportional to confusion scores.

        Total budget is preserved: sum(output) == sum(input for active classes).
        Classes skipped in Phase 2 (n_gen==0) remain 0.
        """
        active = [c for c in deficient_classes if n_gen.get(c, 0) > 0]
        if not active:
            return n_gen

        total_budget = sum(n_gen[c] for c in active)
        conf_sum = sum(float(conf_ema[c]) for c in active)
        if conf_sum <= 0:
            return n_gen

        weights = {c: float(conf_ema[c]) / conf_sum for c in active}
        n_lggp = {c: max(1, round(total_budget * weights[c])) for c in active}

        # Rounding correction: assign residual to most-confused class
        diff = total_budget - sum(n_lggp[c] for c in active)
        if diff != 0:
            top_class = max(active, key=lambda c: conf_ema[c])
            n_lggp[top_class] += diff

        result = {c: 0 for c in deficient_classes}
        result.update(n_lggp)
        return result

    def _do_augmentation(
        self,
        scarce_classes: list[int],
        empty_classes: list[int],
        train_indices: np.ndarray,
        targets: np.ndarray,
        counts: np.ndarray,
        aug_cap: int,
        n_bar: float,
        cfg,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Generate synthetic images using the deterministic mixed strategy.

        Phase 2 — Per-class generation count (Section 4.4 of paper):
          - Empty  : n_gen = aug_cap
          - Scarce, n_c <= aug_cap : n_gen = aug_cap - n_c  (fill to aug_cap)
          - Scarce, n_c >  aug_cap : n_gen = 0  (minimal generation principle)
          - Sufficient             : n_gen = 0

        Phase 2.5 — LGGP redistribution:
          Redistribute total budget proportional to per-class confusion EMA.
          Total budget unchanged; only inter-class allocation changes.

        Phase 3 — Deterministic split per class:
          n_img2img = min(n_c, n_gen)   # use every available source once
          n_txt2img = n_gen - n_img2img

        When use_img2img=0 (ablation): all generation forced to txt2img.
        When use_ddpm=1: uses the class-conditional DDPM instead of SD.
        """
        use_ddpm = bool(int(getattr(cfg, "use_ddpm", 0)))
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

        s_low = float(getattr(cfg, "strength_low", 0.6))
        s_high = float(getattr(cfg, "strength_high", 0.8))
        use_img2img = bool(int(getattr(cfg, "use_img2img", 1)))
        use_lggp = bool(int(getattr(cfg, "use_lggp", 1)))
        max_empty_gen = int(getattr(cfg, "max_empty_gen", 0))  # 0 = no cap

        # Combine deficient classes: Empty union Scarce
        deficient_classes = empty_classes + scarce_classes

        # ── Phase 2: Per-class generation count ───────────────────────────
        n_gen: dict[int, int] = {}
        for c in deficient_classes:
            n_c = int(counts[c])
            if n_c == 0:
                raw = aug_cap
                n_gen[c] = min(raw, max_empty_gen) if max_empty_gen > 0 else raw
            elif n_c <= aug_cap:
                n_gen[c] = aug_cap - n_c
            else:
                # Scarce but above aug_cap -> skip (minimal generation principle)
                n_gen[c] = 0

        # ── Phase 2.5: LGGP redistribution ────────────────────────────────
        if use_lggp and self.conf_ema is not None:
            n_gen_before = dict(n_gen)
            n_gen = self._apply_lggp(n_gen, self.conf_ema, deficient_classes)
            total_budget = sum(v for v in n_gen_before.values())
            print(
                f"  [FedEAS LGGP] client={self.client_id} "
                f"before={n_gen_before} after={n_gen} "
                f"total_budget={total_budget}"
            )

        # ── Phase 3: Generate ──────────────────────────────────────────────
        all_imgs: list[torch.Tensor] = []
        all_labels: list[int] = []
        self.dataset.eval()

        for c in deficient_classes:
            n_c = int(counts[c])
            n_gen_c = n_gen.get(c, 0)

            if n_gen_c <= 0:
                if not use_lggp or self.conf_ema is None:
                    # Log skips only when LGGP is off (otherwise covered by LGGP log)
                    if n_c > aug_cap:
                        print(
                            f"  [FedEAS aug] client={self.client_id} class={c} "
                            f"n_c={n_c} > aug_cap={aug_cap}: skip (minimal generation)"
                        )
                continue

            if use_ddpm:
                # ── DDPM branch: class-conditional generation ──────────────
                generated = self._ddpm_generate(c, n_gen_c, cfg)
                print(
                    f"  [FedEAS aug] client={self.client_id} class={c} "
                    f"n_c={n_c} n_gen={n_gen_c} backend=ddpm"
                )
            else:
                # ── SD branch: img2img + txt2img ───────────────────────────
                src_indices = train_indices[targets == c].tolist()
                src_pool: torch.Tensor | None = None
                if src_indices and use_img2img:
                    raw = torch.stack([self.dataset[i][0] for i in src_indices])
                    base = self._fl_to_sd(raw)
                    src_pool = self._expand_src_pool(base).to(self.device)

                pool_size = len(src_pool) if src_pool is not None else 0
                n_img2img = min(pool_size, n_gen_c) if (use_img2img and src_pool is not None) else 0
                n_txt2img = n_gen_c - n_img2img

                generated = []
                for i in range(n_img2img):
                    src_i = i % len(src_pool)
                    x_01 = (src_pool[src_i:src_i+1].clamp(-1, 1) + 1) / 2
                    strength = random.uniform(s_low, s_high)
                    generated.append(self._img2img(x_01, self._class_prompt(c), strength, cfg))
                for _ in range(n_txt2img):
                    generated.append(self._txt2img(c, cfg))

                print(
                    f"  [FedEAS aug] client={self.client_id} class={c} "
                    f"n_c={n_c} pool={pool_size} n_gen={n_gen_c} "
                    f"img2img={n_img2img} txt2img={n_txt2img}"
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

    # ─── Source augmentation pool ─────────────────────────────────────────

    @staticmethod
    def _expand_src_pool(base: torch.Tensor) -> torch.Tensor:
        """Expand (N, 3, H, W) [-1,1] source tensors to (N*4, 3, H, W) by applying
        3 augmentation variants: hflip / color-jitter / hflip+jitter.
        All ops in [0,1] space; returned tensor is back in [-1,1].
        """
        x01 = (base.clamp(-1, 1) + 1) / 2   # [-1,1] → [0,1]

        def jitter(t: torch.Tensor) -> torch.Tensor:
            t = t * random.uniform(0.8, 1.2)           # brightness
            mean = t.mean(dim=(-2, -1), keepdim=True)
            t = mean + (t - mean) * random.uniform(0.8, 1.2)  # contrast
            return t.clamp(0, 1)

        flipped  = torch.flip(x01, dims=[-1])          # hflip
        jittered = torch.stack([jitter(x01[i]) for i in range(len(x01))])
        flip_jit = torch.stack([jitter(flipped[i]) for i in range(len(flipped))])

        pool_01 = torch.cat([x01, flipped, jittered, flip_jit], dim=0)  # (N*4, 3, H, W)
        return pool_01 * 2 - 1   # [0,1] → [-1,1]

    # ─── DDPM pipeline management ─────────────────────────────────────────

    def _ensure_ddpm(self, cfg):
        """Lazy-load the class-conditional DDPM from checkpoint."""
        if self._ddpm is not None:
            return
        from src.utils.ddpm import ClassCondUnet, ClassCondGaussianDiffusion
        from ema_pytorch import EMA

        ckpt_path = getattr(cfg, "ddpm_model_path", None)
        if not ckpt_path:
            raise ValueError(
                "[FedEAS] use_ddpm=1 but ddpm_model_path is not set. "
                "Train one with scripts/train_ddpm.py or download the released checkpoint."
            )
        sampling_steps = int(getattr(cfg, "ddpm_sampling_steps", 250))

        unet = ClassCondUnet(
            num_classes=self.class_num,
            cond_drop_prob=0.0,       # no dropout at inference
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
        # Support both raw state_dict and checkpoint dicts with 'ema' key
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
        print(f"[FedEAS] DDPM loaded from {ckpt_path}  (sampling_steps={sampling_steps})")

    def _ddpm_generate(self, class_idx: int, n: int, cfg) -> list[torch.Tensor]:
        """Generate n images for class_idx using DDPM.

        Returns list of (3, H, W) float tensors in [0, 1] on CPU,
        matching the format expected by _sd_img_to_fl.
        Generates in chunks of ddpm_batch_size to avoid OOM.
        """
        cond_scale = float(getattr(cfg, "ddpm_cond_scale", 3.0))
        chunk = int(getattr(cfg, "ddpm_batch_size", 64))

        imgs_out: list[torch.Tensor] = []
        remaining = n
        while remaining > 0:
            bs = min(remaining, chunk)
            classes = torch.full((bs,), class_idx, dtype=torch.long, device=self.device)
            with torch.no_grad():
                batch = self._ddpm.sample(classes=classes, cond_scale=cond_scale)  # (bs,3,32,32) [0,1]
            imgs_out.extend(batch.cpu().unbind(0))
            remaining -= bs
        return imgs_out

    # ─── SD pipeline management ───────────────────────────────────────────

    def _ensure_pipe(self):
        if self._pipe is not None:
            return
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        _dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._pipe = StableDiffusionPipeline.from_pretrained(
            self.args.fedeas.sd_model,
            torch_dtype=_dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        # Turbo models (sd-turbo, sdxl-turbo) use their own optimized scheduler;
        # only override with DDIM for standard SD models.
        sd_model = str(self.args.fedeas.sd_model).lower()
        if "turbo" not in sd_model:
            self._pipe.scheduler = DDIMScheduler.from_config(self._pipe.scheduler.config)

        lora_path = getattr(self.args.fedeas, "lora_weights_path", None)
        if lora_path:
            from peft import PeftModel
            self._pipe.unet = PeftModel.from_pretrained(self._pipe.unet, lora_path)
            self._pipe.unet = self._pipe.unet.merge_and_unload()
            print(f"[FedEAS] LoRA loaded & merged from {lora_path}")

        for p in self._pipe.vae.parameters():
            p.requires_grad_(False)
        for p in self._pipe.unet.parameters():
            p.requires_grad_(False)
        self._pipe.set_progress_bar_config(disable=True)

    # ─── Image conversion ─────────────────────────────────────────────────

    def _fl_to_sd(self, imgs: torch.Tensor) -> torch.Tensor:
        """FL-normalised (N,C,H,W) -> SD input [-1,1] (N,3,res,res) on CPU."""
        imgs = imgs.float().cpu()
        if self._fl_mean is not None:
            imgs = imgs * self._fl_std + self._fl_mean
        imgs = imgs * 2.0 - 1.0
        if self._fl_c == 1:
            imgs = imgs.repeat(1, 3, 1, 1)
        res = int(self.args.fedeas.image_resolution)
        if imgs.shape[2] != res or imgs.shape[3] != res:
            imgs = F.interpolate(
                imgs, size=(res, res), mode="bicubic", align_corners=False, antialias=True
            )
            imgs = imgs.clamp(-1.0, 1.0)
        return imgs

    def _load_cache_from_dir(self, cache_dir: str) -> dict[int, torch.Tensor] | None:
        """Load pre-generated images from a prior run's output directory.

        Searches all round_* folders and uses the first one that contains
        this client's images: {cache_dir}/generated/round_*/client_{id}/
        Images are stored as [0,1] PNG and converted via _sd_img_to_fl.
        """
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
            img = TF.to_tensor(Image.open(img_path).convert("RGB"))  # (3, H, W) in [0,1]
            fl_img = self._sd_img_to_fl(img.unsqueeze(0))            # (1, C, fl_h, fl_w)
            per_class.setdefault(cls, []).append(fl_img)

        if not per_class:
            return None

        return {cls: torch.cat(tensors, dim=0) for cls, tensors in per_class.items()}

    def _sd_img_to_fl(self, img_01: torch.Tensor) -> torch.Tensor:
        """SD output [0,1] (N,3,res,res) -> FL-normalised (N,C,fl_h,fl_w) on CPU."""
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

    # ─── Class text prompt ────────────────────────────────────────────────

    _DATASET_CLASS_NAMES: dict[str, list[str]] = {
        "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck"],
        "cifar100": [
            "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
            "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
            "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
            "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
            "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
            "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
            "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
            "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree",
            "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
            "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
            "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
            "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
            "tank", "telephone", "television", "tiger", "tractor", "train", "trout",
            "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
        ],
        "stl10": ["airplane", "bird", "car", "cat", "deer",
                  "dog", "horse", "monkey", "ship", "truck"],
        "fmnist": ["t-shirt", "trouser", "pullover", "dress", "coat",
                   "sandal", "shirt", "sneaker", "bag", "ankle boot"],
        "mnist": [str(i) for i in range(10)],
    }

    # Per-class prompt pool for CIFAR-10: randomised subject + context per call
    # for diversity. Modeled after real CIFAR-10 (web-scraped natural snapshots).
    _CIFAR10_CLASS_PROMPTS: dict[str, dict[str, list[str]]] = {
        "airplane": {
            "subjects": [
                "a commercial passenger airplane", "a white passenger jetliner",
                "a large civil airliner", "a passenger turboprop plane", "a white commercial aircraft",
            ],
            "contexts": [
                "close-up side view taxiing on a runway",
                "close-up parked at an airport gate, seen from the front",
                "close-up side view in flight against blue sky",
                "close-up taking off, seen from the side",
                "close-up on the tarmac, body filling the frame",
                "close-up side view flying low with clouds behind",
                "close-up front three-quarter view on an airport apron",
            ],
        },
        "automobile": {
            "subjects": [
                "a bright red sedan car", "a white hatchback car", "a blue sports car",
                "a silver SUV", "a yellow compact car",
            ],
            "contexts": [
                "close-up side view parked on a sunny street, filling the frame",
                "close-up front view in a parking lot under daylight",
                "close-up three-quarter front view on a bright road",
                "close-up side view on a well-lit street, body filling the frame",
                "close-up rear three-quarter view parked in daylight",
                "close-up front view in a sunny driveway",
                "close-up side view on a road in bright daylight",
            ],
        },
        "bird": {
            "subjects": [
                "a small songbird", "a robin", "a sparrow", "a blue jay", "a pigeon",
            ],
            "contexts": [
                "close-up perched on a branch, filling the frame",
                "close-up sitting on a wooden fence",
                "close-up face and body on a branch with leaves behind",
                "close-up standing on the ground, blurred background",
                "macro shot perched on a twig",
                "close-up on a rooftop, body filling the frame",
                "close-up on a branch, blurred green background",
            ],
        },
        "cat": {
            "subjects": [
                "a tabby cat", "a black cat", "a white cat", "a gray cat", "a calico cat",
            ],
            "contexts": [
                "close-up face and body sitting indoors, filling the frame",
                "close-up lying on a sofa",
                "close-up sitting in a garden, body filling the frame",
                "close-up on a windowsill looking at camera",
                "close-up resting on a bed, face visible",
                "close-up sitting on grass, filling the frame",
                "close-up face shot looking sideways",
            ],
        },
        "deer": {
            "subjects": [
                "a white-tailed deer", "a young deer", "a deer with antlers", "a doe", "a fawn",
            ],
            "contexts": [
                "close-up standing in a meadow, body clearly separated from background",
                "close-up in an open grassy field, body filling the frame",
                "close-up standing at a forest edge, open sky behind",
                "close-up in a clearing with blurred green background",
                "close-up side view in a field, body prominent and clear",
                "close-up facing the camera in a meadow",
                "close-up full body in open grassland, sky visible",
            ],
        },
        "dog": {
            "subjects": [
                "a golden retriever", "a labrador", "a beagle",
                "a mixed breed dog", "a German shepherd",
            ],
            "contexts": [
                "close-up sitting on grass, filling the frame",
                "close-up running in a park, body prominent",
                "close-up standing on a path, blurred background",
                "close-up face and body in a garden",
                "close-up lying on grass, filling the frame",
                "close-up standing on a sidewalk",
                "close-up in a field, body filling the frame",
            ],
        },
        "frog": {
            "subjects": [
                "a green frog", "a tree frog", "a bullfrog",
                "a small pond frog", "a green and brown frog",
            ],
            "contexts": [
                "close-up sitting on a lily pad, filling the frame",
                "close-up on a wet rock, water visible behind",
                "macro shot on a green leaf near water",
                "close-up face and body on a lily pad",
                "close-up perched on a mossy rock by a pond",
                "filling the frame on a green leaf",
                "close-up sitting in shallow blue-green water",
            ],
        },
        "horse": {
            "subjects": [
                "a brown horse", "a black horse", "a chestnut horse",
                "a white horse", "a bay horse",
            ],
            "contexts": [
                "close-up standing in a pasture, body filling the frame",
                "close-up head and neck in a field",
                "close-up in a paddock, body prominent",
                "close-up trotting, filling the frame",
                "close-up standing on a farm, blurred background",
                "close-up side view in a field with sky behind",
                "close-up face and body in an open meadow",
            ],
        },
        "ship": {
            "subjects": [
                "a large ocean cargo ship", "a military naval warship",
                "a white passenger ferry", "a large container ship", "a coast guard cutter",
            ],
            "contexts": [
                "close-up side view of the full hull sailing on blue ocean",
                "close-up front three-quarter view on calm blue sea, full ship visible",
                "close-up broadside view showing the entire ship on the ocean",
                "close-up side profile on open water, full ship filling the frame",
                "close-up three-quarter rear view at sea, full hull visible",
                "close-up side view on blue ocean, ship body filling the frame",
                "close-up front view on the open sea, entire ship visible",
            ],
        },
        "truck": {
            "subjects": [
                "a modern semi truck", "a pickup truck", "a delivery van truck",
                "a large freight truck", "a box truck",
            ],
            "contexts": [
                "close-up side view on a road, filling the frame",
                "close-up front view on a highway",
                "close-up parked on a street, body filling the frame",
                "close-up side view stopped at a road",
                "close-up front three-quarter view on a road",
                "close-up side view driving on a highway",
                "close-up front view parked at a warehouse",
            ],
        },
    }

    _CIFAR10_STYLE_SUFFIXES: list[str] = [
        "amateur snapshot",
        "casual photograph",
        "photo found on the internet",
        "amateur photo",
        "candid snapshot",
    ]

    # Dataset-specific fallback prompt templates (non-CIFAR10 datasets)
    _DATASET_PROMPT_TEMPLATES: dict[str, str] = {
        "cifar100": "a {name}, centered, plain background, bold flat colors, simple illustration",
        "stl10":    "a {name}, centered, plain background, bold flat colors, simple illustration",
        "fmnist":   "a {name} clothing item, white background, flat lay, centered, simple",
        "mnist":    "handwritten digit {name}, white background, black ink, centered",
    }

    def _class_prompt(self, class_idx: int) -> str:
        dataset = getattr(self.args.dataset, "name", "").lower()
        names = self._DATASET_CLASS_NAMES.get(dataset)

        # CIFAR-10: use rich per-class prompt pool with random subject/context/style
        if dataset == "cifar10" and names and class_idx < len(names):
            class_name = names[class_idx]
            pool = self._CIFAR10_CLASS_PROMPTS.get(class_name)
            if pool:
                subject = random.choice(pool["subjects"])
                context = random.choice(pool["contexts"])
                style = random.choice(self._CIFAR10_STYLE_SUFFIXES)
                return f"{subject} {context}, {style}"

        # Fallback for other datasets
        if names and class_idx < len(names):
            name = names[class_idx].replace("_", " ")
            template = self._DATASET_PROMPT_TEMPLATES.get(
                dataset, "a {name}, centered, plain background"
            )
            return template.format(name=name)
        return f"a photo of class {class_idx}, centered, plain background"

    # ─── Generation helpers ───────────────────────────────────────────────

    _NEGATIVE_PROMPT = (
        "black and white, grayscale, monochrome, blurry, low quality, "
        "dark, desaturated, sketch, illustration, drawing, text, watermark, "
        "neon, oversaturated, unrealistic colors, studio lighting, "
        "multiple animals, multiple vehicles, collage, "
        "person, people, human, face"
    )

    def _get_img2img_pipe(self):
        if self._img2img_pipe is None:
            from diffusers import StableDiffusionImg2ImgPipeline
            self._img2img_pipe = StableDiffusionImg2ImgPipeline(
                vae=self._pipe.vae,
                text_encoder=self._pipe.text_encoder,
                tokenizer=self._pipe.tokenizer,
                unet=self._pipe.unet,
                scheduler=self._pipe.scheduler,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
            self._img2img_pipe.set_progress_bar_config(disable=True)
        return self._img2img_pipe

    def _img2img(
        self,
        image_01: torch.Tensor,
        prompt: str,
        strength: float,
        cfg,
    ) -> torch.Tensor:
        """img2img generation. image_01: (1,3,H,W) [0,1] on device -> (3,H,W) [0,1] CPU."""
        pipe = self._get_img2img_pipe()
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                negative_prompt=self._NEGATIVE_PROMPT,
                image=image_01,
                strength=strength,
                num_inference_steps=int(cfg.num_inference_steps),
                guidance_scale=float(cfg.guidance_scale),
                output_type="pt",
            )
        return out.images[0].cpu()

    def _txt2img(self, class_idx: int, cfg) -> torch.Tensor:
        """txt2img generation. Returns (3,H,W) [0,1] CPU."""
        res = int(cfg.image_resolution)
        prompt = self._class_prompt(class_idx)
        with torch.no_grad():
            out = self._pipe(
                prompt=prompt,
                negative_prompt=self._NEGATIVE_PROMPT,
                num_inference_steps=int(cfg.num_inference_steps),
                guidance_scale=float(cfg.guidance_scale),
                height=res,
                width=res,
                output_type="pt",
            )
        return out.images[0].cpu()
