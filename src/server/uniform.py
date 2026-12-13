"""Uniform allocation baseline (server).

The server generates a fixed total budget ``total_budget`` of class-balanced
synthetic images once (class-conditional DDPM by default) and splits them
round-robin into ``client_num`` chunks, so every client-class pair receives
about ``total_budget / (K * C)`` samples regardless of the local label
distribution. Each client receives its chunk at the first augmentation round
in which it participates and replays it every round afterwards.

In the paper, ``total_budget`` is set to the total number of samples FedEAS
generates in the same setting (matched-budget comparison).
"""

from argparse import ArgumentParser, Namespace

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from src.client.uniform import UniformClient
from src.server.fedavg import FedAvgServer
from src.utils.constants import DATA_MEAN, DATA_SHAPE, DATA_STD, NUM_CLASSES


class UniformServer(FedAvgServer):

    algorithm_name = "Uniform"
    all_model_params_personalized = False
    return_diff = False
    client_cls = UniformClient

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument("--aug_interval", type=int, default=10,
                            help="Augmentation trigger interval (rounds)")
        parser.add_argument("--total_budget", type=int, default=13435,
                            help="Total images generated and split across all clients")
        parser.add_argument("--use_augmentation", type=int, default=1)
        parser.add_argument("--save_generated_images", type=int, default=1)
        # Backend switch
        parser.add_argument("--use_ddpm", type=int, default=1,
                            help="1=DDPM (default), 0=Stable Diffusion")
        # DDPM
        parser.add_argument("--ddpm_model_path", type=str, default=None)
        parser.add_argument("--ddpm_sampling_steps", type=int, default=250)
        parser.add_argument("--ddpm_cond_scale", type=float, default=3.0)
        parser.add_argument("--ddpm_batch_size", type=int, default=64)
        # SD
        parser.add_argument("--sd_model", type=str, default="CompVis/stable-diffusion-v1-4")
        parser.add_argument("--lora_weights_path", type=str, default=None)
        parser.add_argument("--image_resolution", type=int, default=512)
        parser.add_argument("--num_inference_steps", type=int, default=30)
        parser.add_argument("--guidance_scale", type=float, default=12.0)
        parser.add_argument("--preloaded_cache_dir", type=str, default=None,
                            help="Path to prior run output dir to load server-generated images from disk")
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        dataset_name = self.args.dataset.name
        self.class_num = NUM_CLASSES[dataset_name]
        fl_shape = DATA_SHAPE[dataset_name]
        self._fl_c, self._fl_h, self._fl_w = fl_shape
        if dataset_name in DATA_MEAN:
            self._fl_mean = torch.tensor(DATA_MEAN[dataset_name]).view(1, -1, 1, 1)
            self._fl_std = torch.tensor(DATA_STD[dataset_name]).view(1, -1, 1, 1)
        else:
            self._fl_mean = None
            self._fl_std = None

        # {client_id: (x_tensor, y_tensor)} — populated lazily at first aug round
        self._client_chunks: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        # Track clients that have already received their chunk (send only once)
        self._sent_clients: set[int] = set()
        self._ddpm = None
        self._pipe = None

    # ─── DDPM generation ─────────────────────────────────────────────────

    def _ensure_generated(self):
        """Generate (or load from disk) total_budget balanced images and split into per-client chunks."""
        if self._client_chunks is not None:
            return

        cfg = self.args.uniform
        preloaded_dir = getattr(cfg, "preloaded_cache_dir", None)
        if preloaded_dir:
            if self._try_load_from_disk(preloaded_dir):
                return

        total_budget = int(cfg.total_budget)
        n_clients = self.client_num

        use_ddpm = bool(int(getattr(cfg, "use_ddpm", 1)))
        backend = "DDPM" if use_ddpm else "SD"
        self.logger.log(
            f"[Uniform] Generating {total_budget} class-balanced {backend} images "
            f"→ split among {n_clients} clients ({total_budget // n_clients} each) ..."
        )
        per_class = total_budget // self.class_num
        remainder = total_budget % self.class_num

        all_imgs: list[torch.Tensor] = []  # FL-normalized, (C, H, W)
        all_labels: list[int] = []

        if use_ddpm:
            self._load_ddpm(cfg)
            chunk_size = int(cfg.ddpm_batch_size)
            cond_scale = float(cfg.ddpm_cond_scale)
            for c in range(self.class_num):
                n_c = per_class + (1 if c < remainder else 0)
                remaining = n_c
                while remaining > 0:
                    bs = min(remaining, chunk_size)
                    classes = torch.full((bs,), c, dtype=torch.long, device=self.device)
                    with torch.no_grad():
                        batch = self._ddpm.sample(classes=classes, cond_scale=cond_scale)
                    batch_fl = self._ddpm_to_fl(batch.cpu())
                    all_imgs.extend(batch_fl.unbind(0))
                    all_labels.extend([c] * bs)
                    remaining -= bs
                self.logger.log(f"  class {c}: {n_c} images")
        else:
            self._load_sd(cfg)
            for c in range(self.class_num):
                n_c = per_class + (1 if c < remainder else 0)
                for _ in range(n_c):
                    img_01 = self._sd_txt2img(c, cfg)   # (3, H, W) [0,1] CPU
                    fl_img = self._sd_to_fl(img_01.unsqueeze(0)).squeeze(0)
                    all_imgs.append(fl_img)
                    all_labels.append(c)
                self.logger.log(f"  class {c}: {n_c} images")

        all_x = torch.stack(all_imgs)    # (total_budget, C, H, W)
        all_y = torch.tensor(all_labels, dtype=torch.long)

        # Save images (pre-normalization for visual inspection: undo FL-norm)
        if bool(int(getattr(cfg, "save_generated_images", 1))):
            self._save_images(all_x, all_y, total_budget)

        # Split: round-robin by class so each client gets balanced subset
        client_x: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_clients)}
        client_y: dict[int, list[int]] = {i: [] for i in range(n_clients)}

        idx = 0
        for c in range(self.class_num):
            n_c = per_class + (1 if c < remainder else 0)
            class_x = all_x[idx: idx + n_c]
            idx += n_c
            for j, img in enumerate(class_x):
                cid = j % n_clients
                client_x[cid].append(img)
                client_y[cid].append(c)

        self._client_chunks = {}
        for cid in range(n_clients):
            if client_x[cid]:
                self._client_chunks[cid] = (
                    torch.stack(client_x[cid]),
                    torch.tensor(client_y[cid], dtype=torch.long),
                )

        total_assigned = sum(v[0].shape[0] for v in self._client_chunks.values())
        self.logger.log(
            f"[Uniform] Done. total_generated={total_budget} "
            f"total_assigned={total_assigned} "
            f"per_client={total_budget // n_clients}±1"
        )

        # Offload generative model from GPU
        if self._ddpm is not None:
            self._ddpm = self._ddpm.cpu()
        if self._pipe is not None:
            self._pipe = self._pipe.to("cpu")
        torch.cuda.empty_cache()

    def _try_load_from_disk(self, cache_dir: str) -> bool:
        """Load server-generated images from a prior run's output directory.

        Expects: {cache_dir}/generated/server/class{c:02d}_{i:04d}.png
        Returns True if successfully loaded, False otherwise.
        """
        from pathlib import Path
        from PIL import Image
        import torchvision.transforms.functional as TF

        img_dir = Path(cache_dir) / "generated" / "server"
        if not img_dir.exists():
            self.logger.log(f"[Uniform] preloaded_cache_dir not found: {img_dir}")
            return False

        per_class: dict[int, list[torch.Tensor]] = {}
        for img_path in sorted(img_dir.glob("class*.png")):
            cls = int(img_path.stem.split("_")[0].replace("class", ""))
            img = TF.to_tensor(Image.open(img_path).convert("RGB"))  # [0,1]
            fl_img = self._ddpm_to_fl(img.unsqueeze(0)).squeeze(0)   # (C, H, W)
            per_class.setdefault(cls, []).append(fl_img)

        if not per_class:
            return False

        all_imgs = []
        all_labels = []
        for cls, tensors in per_class.items():
            all_imgs.extend(tensors)
            all_labels.extend([cls] * len(tensors))

        all_x = torch.stack(all_imgs)
        all_y = torch.tensor(all_labels, dtype=torch.long)
        total = len(all_x)
        n_clients = self.client_num

        # Same round-robin split as _ensure_generated
        client_x: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_clients)}
        client_y: dict[int, list[int]] = {i: [] for i in range(n_clients)}
        for c in sorted(per_class.keys()):
            idxs = (all_y == c).nonzero(as_tuple=True)[0]
            for j, idx in enumerate(idxs):
                cid = j % n_clients
                client_x[cid].append(all_x[idx])
                client_y[cid].append(c)

        self._client_chunks = {}
        for cid in range(n_clients):
            if client_x[cid]:
                self._client_chunks[cid] = (
                    torch.stack(client_x[cid]),
                    torch.tensor(client_y[cid], dtype=torch.long),
                )

        self.logger.log(
            f"[Uniform] Loaded {total} images from disk → "
            f"split among {n_clients} clients (~{total // n_clients} each)"
        )
        return True

    def _ddpm_to_fl(self, imgs_01: torch.Tensor) -> torch.Tensor:
        """Convert DDPM output [0,1] (N,C,H,W) → FL-normalized tensor."""
        imgs = imgs_01.float()
        # Resize if needed (DDPM generates 32×32, FL may differ)
        if imgs.shape[2] != self._fl_h or imgs.shape[3] != self._fl_w:
            imgs = F.interpolate(
                imgs, size=(self._fl_h, self._fl_w),
                mode="bilinear", align_corners=False, antialias=True,
            )
        # Grayscale conversion
        if self._fl_c == 1:
            imgs = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
        # Normalize
        if self._fl_mean is not None:
            imgs = (imgs - self._fl_mean) / self._fl_std
        return imgs

    def _save_images(self, all_x_fl: torch.Tensor, all_y: torch.Tensor, total: int):
        import torchvision
        img_dir = self.output_dir / "generated" / "server"
        img_dir.mkdir(parents=True, exist_ok=True)
        # Undo FL-norm for saving
        if self._fl_mean is not None:
            imgs = all_x_fl * self._fl_std + self._fl_mean
        else:
            imgs = all_x_fl
        imgs = imgs.clamp(0.0, 1.0)
        for i in range(total):
            lbl = int(all_y[i])
            torchvision.utils.save_image(imgs[i], img_dir / f"class{lbl:02d}_{i:04d}.png")

    # ─── SD generation ───────────────────────────────────────────────────

    def _load_sd(self, cfg):
        if self._pipe is not None:
            return
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        _dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._pipe = StableDiffusionPipeline.from_pretrained(
            cfg.sd_model,
            torch_dtype=_dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        sd_model = str(cfg.sd_model).lower()
        if "turbo" not in sd_model:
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
        self._pipe = self._pipe.to(self.device)
        self.logger.log(f"[Uniform] SD loaded: {cfg.sd_model}")

    def _sd_txt2img(self, class_idx: int, cfg) -> torch.Tensor:
        """Generate one image via txt2img. Returns (3, H, W) [0,1] CPU."""
        from src.client.fedeas import FedEASClient

        # Proxy that satisfies _class_prompt's attribute lookups
        class _Proxy:
            _DATASET_CLASS_NAMES = FedEASClient._DATASET_CLASS_NAMES
            _CIFAR10_CLASS_PROMPTS = FedEASClient._CIFAR10_CLASS_PROMPTS
            _CIFAR10_STYLE_SUFFIXES = FedEASClient._CIFAR10_STYLE_SUFFIXES
            _DATASET_PROMPT_TEMPLATES = FedEASClient._DATASET_PROMPT_TEMPLATES

        proxy = _Proxy()
        proxy.args = self.args
        prompt = FedEASClient._class_prompt(proxy, class_idx)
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

    def _sd_to_fl(self, imgs_01: torch.Tensor) -> torch.Tensor:
        """Convert SD output [0,1] (N,3,H,W) → FL-normalized tensor."""
        imgs = imgs_01.float()
        if imgs.shape[2] != self._fl_h or imgs.shape[3] != self._fl_w:
            imgs = F.interpolate(
                imgs, size=(self._fl_h, self._fl_w),
                mode="bilinear", align_corners=False, antialias=True,
            )
        if self._fl_c == 1:
            imgs = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
        if self._fl_mean is not None:
            imgs = (imgs - self._fl_mean) / self._fl_std
        return imgs

    # ─── DDPM generation ─────────────────────────────────────────────────

    def _load_ddpm(self, cfg):
        if self._ddpm is not None:
            return
        from ema_pytorch import EMA
        from src.utils.ddpm import ClassCondGaussianDiffusion, ClassCondUnet

        ckpt_path = getattr(cfg, "ddpm_model_path", None)
        if not ckpt_path:
            raise ValueError("[Uniform] ddpm_model_path is not set.")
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
        self.logger.log(
            f"[Uniform] DDPM loaded from {ckpt_path}  "
            f"(sampling_steps={sampling_steps})"
        )

    # ─── FL-bench protocol ────────────────────────────────────────────────

    def package(self, client_id: int) -> dict:
        pkg = super().package(client_id)
        cfg = self.args.uniform
        aug_on = bool(int(getattr(cfg, "use_augmentation", 1)))
        aug_interval = int(cfg.aug_interval)
        do_aug = (
            aug_on
            and aug_interval > 0
            and (self.current_epoch + 1) % aug_interval == 0
        )
        pkg["do_augmentation"] = do_aug

        # Send chunk only once per client (cache on client side)
        if do_aug and client_id not in self._sent_clients:
            self._ensure_generated()
            chunk = self._client_chunks.get(client_id)
            if chunk is not None:
                pkg["syn_x"], pkg["syn_y"] = chunk
                self._sent_clients.add(client_id)
                self.logger.log(
                    f"[Uniform] Sent {chunk[0].shape[0]} images to client {client_id} "
                    f"(round {self.current_epoch + 1})"
                )
        else:
            pkg["syn_x"] = None
            pkg["syn_y"] = None

        return pkg
