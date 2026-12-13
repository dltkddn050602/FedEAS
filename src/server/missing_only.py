"""Missing-Only synthetic allocation baseline.

Distributes a global budget only over missing (client, class) pairs:
  E0 = {(k, c): n_k^c == 0}

Non-missing pairs never receive synthetic samples. Missing pairs are sorted by
(client_id, class_id), then the budget is split uniformly with deterministic
remainder assignment.
"""

from argparse import ArgumentParser, Namespace

import numpy as np
from omegaconf import DictConfig

from src.client.missing_only import MissingOnlyClient
from src.server.deficit_prop import (
    client_class_count_table,
    save_allocation_diagnostics,
)
from src.server.fedavg import FedAvgServer
from src.utils.constants import NUM_CLASSES


def missing_only_allocation(
    client_class_counts: dict[int, np.ndarray],
    budget: int,
    class_num: int,
) -> dict[int, np.ndarray]:
    client_ids = sorted(client_class_counts.keys())
    n_gen = {k: np.zeros(class_num, dtype=int) for k in client_ids}

    missing_pairs = [
        (k, c)
        for k in client_ids
        for c in range(class_num)
        if int(client_class_counts[k][c]) == 0
    ]

    if not missing_pairs or budget <= 0:
        return n_gen

    base = budget // len(missing_pairs)
    rem = budget % len(missing_pairs)

    for rank, (k, c) in enumerate(missing_pairs):
        n_gen[k][c] = base + (1 if rank < rem else 0)

    return n_gen


class MissingOnlyServer(FedAvgServer):
    algorithm_name = "MissingOnly"
    all_model_params_personalized = False
    return_diff = False
    client_cls = MissingOnlyClient

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument("--aug_interval", type=int, default=1)
        parser.add_argument("--budget", type=int, default=13435)
        parser.add_argument("--use_augmentation", type=int, default=1)
        parser.add_argument("--save_generated_images", type=int, default=1)
        parser.add_argument("--use_ddpm", type=int, default=1)
        parser.add_argument("--ddpm_model_path", type=str, default=None)
        parser.add_argument("--ddpm_sampling_steps", type=int, default=250)
        parser.add_argument("--ddpm_cond_scale", type=float, default=3.0)
        parser.add_argument("--ddpm_batch_size", type=int, default=64)
        parser.add_argument("--sd_model", type=str, default="CompVis/stable-diffusion-v1-4")
        parser.add_argument("--lora_weights_path", type=str, default=None)
        parser.add_argument("--image_resolution", type=int, default=128)
        parser.add_argument("--num_inference_steps", type=int, default=30)
        parser.add_argument("--guidance_scale", type=float, default=12.0)
        parser.add_argument("--preloaded_cache_dir", type=str, default=None)
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        self.class_num = NUM_CLASSES[self.args.dataset.name]
        self._client_ngen = self._compute_allocations()

    def _compute_allocations(self) -> dict[int, np.ndarray]:
        cfg = self.args.missing_only
        budget = int(cfg.budget)
        client_class_counts = client_class_count_table(self, self.class_num)
        n_gen = missing_only_allocation(client_class_counts, budget, self.class_num)
        save_allocation_diagnostics(
            self.output_dir,
            self.algorithm_name,
            budget,
            client_class_counts,
            n_gen,
            self.class_num,
        )

        missing_pairs = int(
            sum(int((counts == 0).sum()) for counts in client_class_counts.values())
        )
        total_allocated = int(sum(int(v.sum()) for v in n_gen.values()))
        non_missing_allocated = int(
            sum(
                int(n_gen[k][c])
                for k, counts in client_class_counts.items()
                for c in range(self.class_num)
                if int(counts[c]) > 0
            )
        )

        print(f"[MissingOnly] Budget requested : {budget}")
        print(f"[MissingOnly] Missing pairs    : {missing_pairs}")
        print(f"[MissingOnly] Total allocated  : {total_allocated}")
        print(f"[MissingOnly] Difference       : {total_allocated - budget}")

        assert non_missing_allocated == 0, (
            "MissingOnly allocated synthetic samples to non-missing pairs."
        )
        if missing_pairs == 0 or budget <= 0:
            assert total_allocated == 0, "MissingOnly should allocate zero with no missing pairs."
        else:
            assert total_allocated == budget, (
                f"MissingOnly allocation {total_allocated} != requested budget {budget}"
            )

        return n_gen

    def package(self, client_id: int) -> dict:
        pkg = super().package(client_id)
        cfg = self.args.missing_only
        aug_on = bool(int(getattr(cfg, "use_augmentation", 1)))
        aug_interval = int(cfg.aug_interval)
        pkg["do_augmentation"] = (
            aug_on
            and aug_interval > 0
            and (self.current_epoch + 1) % aug_interval == 0
        )
        pkg["output_dir"] = str(self.output_dir)
        pkg["current_round"] = self.current_epoch + 1
        client_ngen = self._client_ngen.get(client_id, np.zeros(self.class_num, dtype=int))
        pkg["n_gen"] = {int(c): int(client_ngen[c]) for c in range(self.class_num)}
        pkg["preloaded_cache_dir"] = getattr(cfg, "preloaded_cache_dir", None)
        return pkg
