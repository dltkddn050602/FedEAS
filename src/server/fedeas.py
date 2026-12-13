"""FedEAS server: Entropy-Adaptive Synthesis.

The server runs standard FedAvg aggregation and tells clients when to
generate (``aug_interval``). All budget decisions are made on the client
side from the local label distribution (see ``src/client/fedeas.py``).

Optional extension (disabled in the paper, ``use_lggp=0``): the server keeps
an EMA of per-class error rates from client test metrics and broadcasts it so
clients can redistribute their budget across deficient classes.
"""

from argparse import ArgumentParser, Namespace

import numpy as np
from omegaconf import DictConfig

from src.client.fedeas import FedEASClient
from src.server.fedavg import FedAvgServer
from src.utils.constants import NUM_CLASSES


class FedEASServer(FedAvgServer):

    algorithm_name = "FedEAS"
    all_model_params_personalized = False
    return_diff = False
    client_cls = FedEASClient

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        # Augmentation trigger
        parser.add_argument("--aug_interval", type=int, default=1)
        parser.add_argument("--rho_min", type=float, default=0.0)
        # Stable Diffusion backend (optional; used only when use_ddpm=0)
        parser.add_argument("--sd_model", type=str, default="stabilityai/sd-turbo")
        parser.add_argument("--lora_weights_path", type=str, default=None)
        parser.add_argument("--image_resolution", type=int, default=512)
        parser.add_argument("--num_inference_steps", type=int, default=4)
        parser.add_argument("--guidance_scale", type=float, default=0.0)
        # img2img strength range (used for U(s_low, s_high) sampling)
        parser.add_argument("--strength_low", type=float, default=0.6)
        parser.add_argument("--strength_high", type=float, default=0.8)
        parser.add_argument("--max_empty_gen", type=int, default=0,
                            help="Max synthetic images per empty class (0=no cap, use aug_cap)")
        parser.add_argument("--use_lggp", type=int, default=0,
                            help="1=enable Phase 2.5 LGGP redistribution, 0=disable")
        parser.add_argument("--alpha_ema", type=float, default=0.3)
        # Entropy-adaptive budget: aug_cap = floor(n_bar^gamma * (1 - H_tilde) * beta)
        parser.add_argument("--beta", type=float, default=12.0,
                            help="aug_cap scaling factor")
        parser.add_argument("--size_exponent", type=float, default=0.5,
                            help="Exponent gamma for n_bar^gamma in aug_cap; 0.5 reproduces sqrt(n_bar)")
        parser.add_argument("--use_augmentation", type=int, default=1)
        parser.add_argument("--use_img2img", type=int, default=0,
                            help="SD backend only: 1=img2img from local samples + txt2img, 0=txt2img only")
        parser.add_argument("--save_generated_images", type=int, default=1)
        # Class-conditional DDPM backend (used in the paper)
        parser.add_argument("--use_ddpm", type=int, default=1,
                            help="1=class-conditional DDPM (paper), 0=Stable Diffusion")
        parser.add_argument("--ddpm_model_path", type=str, default=None,
                            help="Path to trained DDPM checkpoint (.pt), required when use_ddpm=1")
        parser.add_argument("--ddpm_sampling_steps", type=int, default=250,
                            help="DDIM steps for DDPM inference")
        parser.add_argument("--ddpm_cond_scale", type=float, default=3.0,
                            help="Classifier-free guidance scale for DDPM sampling")
        parser.add_argument("--ddpm_batch_size", type=int, default=64,
                            help="Chunk size for DDPM generation to avoid OOM")
        parser.add_argument("--preloaded_cache_dir", type=str, default=None,
                            help="Path to a prior run's output dir to load generated images from disk")
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        self.class_num = NUM_CLASSES[self.args.dataset.name]
        # LGGP confusion EMA — uniform init
        self.conf_ema: np.ndarray = np.ones(self.class_num) / self.class_num

    def package(self, client_id: int) -> dict:
        pkg = super().package(client_id)
        cfg = self.args.fedeas
        aug_on = bool(int(getattr(cfg, "use_augmentation", 1)))
        aug_interval = int(cfg.aug_interval)
        pkg["do_augmentation"] = (
            aug_on
            and aug_interval > 0
            and (self.current_epoch + 1) % aug_interval == 0
        )
        pkg["output_dir"] = str(self.output_dir)
        pkg["current_round"] = self.current_epoch + 1
        pkg["conf_ema"] = self.conf_ema.copy()
        pkg["preloaded_cache_dir"] = getattr(self.args.fedeas, "preloaded_cache_dir", None)
        return pkg

    def train_one_round(self):
        super().train_one_round()
        cfg = self.args.fedeas
        if bool(int(getattr(cfg, "use_lggp", 1))):
            self._update_confusion_ema()

    def _update_confusion_ema(self):
        """Build confusion matrix from client test metrics and update conf_ema via EMA."""
        epoch = self.current_epoch
        preds: list[int] = []
        targets: list[int] = []

        for i in self.selected_clients:
            client_data = self.client_metrics.get(i, {})
            epoch_data = client_data.get(epoch, {})
            before = epoch_data.get("before", {})
            m = before.get("test", None)
            if m is not None and m.size > 0:
                preds.extend([int(p) for p in m._predicts])
                targets.extend([int(t) for t in m._targets])

        if len(preds) == 0:
            return

        C = self.class_num
        conf_matrix = np.zeros((C, C), dtype=np.float64)
        for t, p in zip(targets, preds):
            if 0 <= t < C and 0 <= p < C:
                conf_matrix[t][p] += 1

        # Row-normalize
        row_sums = conf_matrix.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        conf_matrix /= row_sums

        # conf_score[c] = 1 - diagonal (per-class error rate)
        conf_score = 1.0 - np.diag(conf_matrix)

        # EMA update
        alpha_ema = float(getattr(self.args.fedeas, "alpha_ema", 0.3))
        self.conf_ema = alpha_ema * conf_score + (1 - alpha_ema) * self.conf_ema

        top5 = np.argsort(self.conf_ema)[::-1][:5]
        self.logger.log(
            f"[FedEAS LGGP] conf_ema updated | top5 confused classes={list(top5)} "
            f"scores={[f'{self.conf_ema[c]:.3f}' for c in top5]}"
        )
