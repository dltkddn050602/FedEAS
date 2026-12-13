from argparse import ArgumentParser, Namespace
from typing import Any

import torch
import torch.nn.functional as F

from src.client.fedmix import FedMixClient
from src.server.fedavg import FedAvgServer
from src.utils.constants import NUM_CLASSES


class FedMixServer(FedAvgServer):
    algorithm_name = "FedMix"
    all_model_params_personalized = False
    return_diff = False
    client_cls = FedMixClient

    _FEDMIX_LAMBDAS = {
        "femnist": 0.2,
        "cifar10": 0.05,
        "cifar100": 0.1,
        "shakespeare": 0.1,
    }
    _NAIVEMIX_LAMBDAS = {
        "femnist": 0.2,
        "cifar10": 0.1,
        "cifar100": 0.1,
        "shakespeare": 0.1,
    }

    def __init__(self, args, init_trainer=True, init_model=True):
        super().__init__(args, init_trainer=init_trainer, init_model=init_model)
        self.mean_data: torch.Tensor | None = None
        self.mean_targets: torch.Tensor | None = None
        self.mean_client_ids: torch.Tensor | None = None
        self.mixup_lambda = self._resolve_mixup_lambda()
        self._set_algorithm_name()
        self.refresh_mean_augmented_data()

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument("--variant", type=str, default="fedmix")
        parser.add_argument("--mixup_lambda", type=float, default=-1.0)
        parser.add_argument("--mean_batch_size", type=int, default=0)
        parser.add_argument("--include_self", type=int, default=0)
        parser.add_argument("--shuffle_mean_data", type=int, default=0)
        parser.add_argument("--refresh_mean_every", type=int, default=0)
        parser.add_argument("--mu", type=float, default=0.0)
        return parser.parse_args(args_list)

    def _set_algorithm_name(self):
        variant_name = {
            "fedmix": "FedMix",
            "naivemix": "NaiveMix",
            "localmix": "LocalMix",
        }.get(self.args.fedmix.variant.lower(), self.args.fedmix.variant)
        self.algorithm_name = (
            f"FedProx+{variant_name}" if self.args.fedmix.mu > 0 else variant_name
        )

    def _resolve_mixup_lambda(self) -> float:
        if self.args.fedmix.mixup_lambda >= 0:
            return float(self.args.fedmix.mixup_lambda)
        variant = self.args.fedmix.variant.lower()
        if variant == "naivemix":
            table = self._NAIVEMIX_LAMBDAS
        else:
            table = self._FEDMIX_LAMBDAS
        return table.get(self.args.dataset.name, 0.05)

    @torch.no_grad()
    def refresh_mean_augmented_data(self):
        if self.args.fedmix.variant.lower() == "localmix":
            return

        self.dataset.train()
        num_classes = NUM_CLASSES[self.args.dataset.name]
        mean_batch_size = int(self.args.fedmix.mean_batch_size)
        mean_data, mean_targets, mean_client_ids = [], [], []

        generator = torch.Generator().manual_seed(self.args.common.seed)
        for client_id in self.train_clients:
            indices = torch.as_tensor(
                self.client_data_indices[client_id]["train"], dtype=torch.long
            )
            if len(indices) == 0:
                continue
            if self.args.fedmix.shuffle_mean_data:
                indices = indices[torch.randperm(len(indices), generator=generator)]

            chunk_size = len(indices) if mean_batch_size <= 0 else mean_batch_size
            for start in range(0, len(indices), chunk_size):
                chunk = indices[start : start + chunk_size].tolist()
                if len(chunk) == 0:
                    continue
                xs, ys = [], []
                for sample_idx in chunk:
                    x, y = self.dataset[int(sample_idx)]
                    xs.append(x.float())
                    ys.append(int(y))

                y_tensor = torch.tensor(ys, dtype=torch.long)
                mean_data.append(torch.stack(xs).mean(dim=0).cpu())
                mean_targets.append(
                    F.one_hot(y_tensor, num_classes=num_classes)
                    .float()
                    .mean(dim=0)
                    .cpu()
                )
                mean_client_ids.append(client_id)

        if len(mean_data) == 0:
            raise RuntimeError("No client training samples are available for FedMix.")

        self.mean_data = torch.stack(mean_data)
        self.mean_targets = torch.stack(mean_targets)
        self.mean_client_ids = torch.tensor(mean_client_ids, dtype=torch.long)
        self.logger.log(
            f"{self.algorithm_name}: prepared {len(self.mean_data)} mean augmented "
            f"samples (M={self.args.fedmix.mean_batch_size or 'all local samples'})."
        )

    def train_one_round(self):
        refresh_every = int(self.args.fedmix.refresh_mean_every)
        if (
            refresh_every > 0
            and self.current_epoch > 0
            and self.current_epoch % refresh_every == 0
        ):
            self.refresh_mean_augmented_data()
        super().train_one_round()

    def display_metrics(self):
        super().display_metrics()
        self._log_selected_client_metrics()

        round_idx = self.current_epoch + 1
        log_parts = [f"[FedMix] round {round_idx}/{self.args.common.global_epoch}"]

        if (
            round_idx in self.test_results
            and "centralized" in self.test_results[round_idx]
        ):
            metrics = self.test_results[round_idx]["centralized"]["after"]
            if self.args.common.test.server.test:
                log_parts.append(
                    f"centralized_test_acc={metrics['test'].accuracy:.2f}%"
                )
                log_parts.append(f"centralized_test_loss={metrics['test'].loss:.4f}")
            if self.args.common.test.server.val:
                log_parts.append(f"centralized_val_acc={metrics['val'].accuracy:.2f}%")
            if self.args.common.test.server.train:
                log_parts.append(
                    f"centralized_train_acc={metrics['train'].accuracy:.2f}%"
                )

        self.logger.log(" | ".join(log_parts))

    def _log_selected_client_metrics(self):
        if not self.verbose or not self.args.common.test.client.test:
            return

        if any(
            self.client_metrics.get(client_id, {})
            .get(self.current_epoch, {})
            .get("message")
            for client_id in self.selected_clients
        ):
            return

        epoch_metrics = []
        for client_id in self.selected_clients:
            metrics_by_epoch = self.client_metrics.get(client_id, {})
            if self.current_epoch not in metrics_by_epoch:
                continue
            metrics = metrics_by_epoch[self.current_epoch]
            before = metrics["before"]["test"]
            after = metrics["after"]["test"]
            epoch_metrics.append(
                f"client [{client_id}]\t(testset)\t"
                f"loss: {before.loss:.4f} -> {after.loss:.4f}\t"
                f"accuracy: {before.accuracy:.2f}% -> {after.accuracy:.2f}%"
            )

        if epoch_metrics:
            self.logger.log(*epoch_metrics, sep="\n")
        else:
            self.logger.log(
                "[FedMix] no selected-client test metrics were collected. "
                "Check common.client_side_evaluation and common.test.client.test."
            )

    def package(self, client_id: int) -> dict[str, Any]:
        package = super().package(client_id)
        package["mixup_lambda"] = self.mixup_lambda

        if self.args.fedmix.variant.lower() != "localmix":
            if self.args.fedmix.include_self:
                mask = torch.ones_like(self.mean_client_ids, dtype=torch.bool)
            else:
                mask = self.mean_client_ids != client_id
                if not mask.any():
                    mask = torch.ones_like(self.mean_client_ids, dtype=torch.bool)
            package["mean_data"] = self.mean_data[mask]
            package["mean_targets"] = self.mean_targets[mask]

        return package
