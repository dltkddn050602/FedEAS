"""DeficitProp Server — Deficit-Proportional global budget allocation.

Budget B is allocated globally across all (client, class) pairs proportionally
to each pair's per-class deficit:
  deficit[k][c] = max(0, n_bar_k - count[k][c])   where n_bar_k = N_k / C

The allocation is computed once at server init and sent to clients on each
aug_interval round. Clients generate (once, cached) and replay every round.
"""

import math
import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from src.client.deficit_prop import DeficitPropClient
from src.server.fedavg import FedAvgServer
from src.utils.constants import NUM_CLASSES


def client_class_count_table(server: FedAvgServer, class_num: int) -> dict[int, np.ndarray]:
    targets = np.asarray(server.dataset.targets)
    client_class_counts: dict[int, np.ndarray] = {}
    for client_id in server.train_clients:
        train_indices = server.client_data_indices[client_id]["train"]
        client_targets = targets[train_indices]
        client_class_counts[client_id] = np.bincount(
            client_targets,
            minlength=class_num,
        )
    return client_class_counts


def normalized_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 1.0
    probs = counts.astype(float) / total
    probs = probs[probs > 0]
    if len(probs) <= 1:
        return 0.0
    return float(-(probs * np.log(probs)).sum() / math.log(len(counts)))


def save_allocation_diagnostics(
    output_dir: str | Path,
    method_name: str,
    budget: int,
    client_class_counts: dict[int, np.ndarray],
    n_gen: dict[int, np.ndarray],
    class_num: int,
):
    """Persist allocation diagnostics for paper figures and sanity checks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total_allocated = 0
    total_deficit = 0.0
    for k in sorted(client_class_counts):
        counts = client_class_counts[k].astype(float)
        N_k = float(counts.sum())
        n_bar = N_k / class_num if N_k > 0 else 0.0
        deficits = np.maximum(0.0, n_bar - counts)
        gen = n_gen.get(k, np.zeros(class_num, dtype=int)).astype(int)
        total_allocated += int(gen.sum())
        total_deficit += float(deficits.sum())
        rows.append({
            "client_id": int(k),
            "real_total": int(N_k),
            "n_bar": float(n_bar),
            "norm_entropy": normalized_entropy(counts),
            "skew_score": 1.0 - normalized_entropy(counts),
            "deficient_pairs": int((deficits > 0).sum()),
            "deficit_total": float(deficits.sum()),
            "generated_total": int(gen.sum()),
            "real_counts": [int(x) for x in counts.tolist()],
            "deficits": [float(x) for x in deficits.tolist()],
            "generated_counts": [int(x) for x in gen.tolist()],
        })

    summary = {
        "method": method_name,
        "budget_requested": int(budget),
        "budget_allocated": int(total_allocated),
        "budget_difference": int(total_allocated - budget),
        "class_num": int(class_num),
        "client_num": int(len(client_class_counts)),
        "total_deficit": float(total_deficit),
        "clients": rows,
    }
    with (output_dir / "allocation_diagnostics.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (output_dir / "allocation_diagnostics.csv").open("w") as f:
        f.write(
            "client_id,real_total,n_bar,norm_entropy,skew_score,"
            "deficient_pairs,deficit_total,generated_total\n"
        )
        for row in rows:
            f.write(
                f"{row['client_id']},{row['real_total']},{row['n_bar']:.6f},"
                f"{row['norm_entropy']:.6f},{row['skew_score']:.6f},"
                f"{row['deficient_pairs']},{row['deficit_total']:.6f},"
                f"{row['generated_total']}\n"
            )


def deficit_prop_allocation(
    client_class_counts: dict[int, np.ndarray],
    budget: int,
    class_num: int,
) -> dict[int, np.ndarray]:
    """Deficit-Proportional Allocation of a global budget B.

    Returns n_gen[k] as int ndarray of shape (class_num,) for each client k.

    Guarantees (when feasible):
      sum(n_gen) == budget   (within K*C rounding)
      n_gen[k][c] <= floor(deficit[k][c]) for all (k, c)
      n_gen[k][c] >= 0 for all (k, c)
    """
    client_ids = sorted(client_class_counts.keys())

    # Step 1: Per-pair deficit
    deficits: dict[int, np.ndarray] = {}
    for k in client_ids:
        counts = client_class_counts[k].astype(float)
        N_k = float(counts.sum())
        if N_k == 0:
            deficits[k] = np.zeros(class_num, dtype=float)
            continue
        n_bar_k = N_k / class_num
        deficits[k] = np.maximum(0.0, n_bar_k - counts)

    # Step 2: Total deficit
    D_total = float(sum(deficits[k].sum() for k in client_ids))

    n_gen: dict[int, np.ndarray] = {}

    # Edge case: all clients already balanced
    if D_total == 0.0:
        for k in client_ids:
            n_gen[k] = np.zeros(class_num, dtype=int)
        return n_gen

    # Steps 3-5: raw proportional → floor → cap at floor(deficit)
    for k in client_ids:
        raw = budget * deficits[k] / D_total
        floored = np.floor(raw).astype(int)
        deficit_floor = np.floor(deficits[k]).astype(int)
        n_gen[k] = np.minimum(floored, deficit_floor)

    # Step 6: Distribute remaining budget using largest-remainder method
    current_total = int(sum(int(n_gen[k].sum()) for k in client_ids))
    remaining = budget - current_total

    # Sort (k, c) pairs by deficit descending to give priority to largest deficits
    pairs: list[tuple[int, int, float]] = []
    for k in client_ids:
        for c in range(class_num):
            pairs.append((k, c, float(deficits[k][c])))
    pairs.sort(key=lambda x: x[2], reverse=True)

    for k, c, deficit_kc in pairs:
        if remaining <= 0:
            break
        room = int(math.floor(deficit_kc)) - int(n_gen[k][c])
        if room > 0:
            add = min(room, remaining)
            n_gen[k][c] += add
            remaining -= add

    return n_gen


class DeficitPropServer(FedAvgServer):

    algorithm_name = "DeficitProp"
    all_model_params_personalized = False
    return_diff = False
    client_cls = DeficitPropClient

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument("--aug_interval", type=int, default=1,
                            help="Augmentation trigger interval (rounds)")
        parser.add_argument("--budget", type=int, default=13435,
                            help="Total synthetic generation budget B")
        parser.add_argument("--use_augmentation", type=int, default=1)
        parser.add_argument("--save_generated_images", type=int, default=1)
        # DDPM backend
        parser.add_argument("--use_ddpm", type=int, default=1,
                            help="1=DDPM (default), 0=Stable Diffusion")
        parser.add_argument("--ddpm_model_path", type=str, default=None)
        parser.add_argument("--ddpm_sampling_steps", type=int, default=250)
        parser.add_argument("--ddpm_cond_scale", type=float, default=3.0)
        parser.add_argument("--ddpm_batch_size", type=int, default=64)
        # SD backend (fallback)
        parser.add_argument("--sd_model", type=str, default="CompVis/stable-diffusion-v1-4")
        parser.add_argument("--lora_weights_path", type=str, default=None)
        parser.add_argument("--image_resolution", type=int, default=128)
        parser.add_argument("--num_inference_steps", type=int, default=30)
        parser.add_argument("--guidance_scale", type=float, default=12.0)
        parser.add_argument("--preloaded_cache_dir", type=str, default=None,
                            help="Path to prior run output dir to reload cached images")
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        self.class_num = NUM_CLASSES[self.args.dataset.name]
        self._client_ngen: dict[int, np.ndarray] = self._compute_allocations()

    def _compute_allocations(self) -> dict[int, np.ndarray]:
        """Compute deficit-proportional allocation once at init and print sanity check."""
        cfg = self.args.deficit_prop
        budget = int(cfg.budget)

        client_class_counts = client_class_count_table(self, self.class_num)

        n_gen = deficit_prop_allocation(client_class_counts, budget, self.class_num)
        save_allocation_diagnostics(
            self.output_dir,
            self.algorithm_name,
            budget,
            client_class_counts,
            n_gen,
            self.class_num,
        )

        # ── Sanity checks ─────────────────────────────────────────────────
        total_allocated = int(sum(int(n_gen[k].sum()) for k in n_gen))
        K = len(self.train_clients)
        C = self.class_num

        print(f"\n{'='*60}")
        print(f"[DeficitProp] Budget requested : {budget}")
        print(f"[DeficitProp] Total allocated  : {total_allocated}")
        print(f"[DeficitProp] Difference       : {total_allocated - budget}")
        print(f"[DeficitProp] K={K} clients, C={C} classes  (tolerance K*C={K*C})")
        print(f"{'='*60}")
        print(f"[DeficitProp] Per-client breakdown:")
        for k in sorted(n_gen.keys()):
            total_k = int(n_gen[k].sum())
            nonzero = {c: int(n_gen[k][c]) for c in range(C) if n_gen[k][c] > 0}
            real_total = int(client_class_counts[k].sum())
            print(f"  client {k:3d}: real={real_total:5d}  gen={total_k:5d}  by_class={nonzero}")
        print(f"{'='*60}\n")

        # Property checks
        for k in n_gen:
            counts = client_class_counts[k].astype(float)
            N_k = float(counts.sum())
            if N_k == 0:
                assert (n_gen[k] == 0).all(), f"Non-zero gen for empty client {k}"
                continue
            n_bar_k = N_k / C
            for c in range(C):
                deficit_kc = max(0.0, n_bar_k - float(counts[c]))
                assert int(n_gen[k][c]) >= 0, \
                    f"Negative n_gen at k={k}, c={c}"
                assert int(n_gen[k][c]) <= math.floor(deficit_kc) + 1, \
                    f"Over-generation k={k}, c={c}: n_gen={n_gen[k][c]} deficit_floor={math.floor(deficit_kc)}"

        assert abs(total_allocated - budget) <= K * C, (
            f"Total allocation {total_allocated} deviates from budget {budget} "
            f"by more than K*C={K*C}"
        )

        return n_gen

    def package(self, client_id: int) -> dict:
        pkg = super().package(client_id)
        cfg = self.args.deficit_prop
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
