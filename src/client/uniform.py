"""Uniform allocation baseline (client).

Receives a one-time chunk of class-balanced synthetic images from the server,
caches it, and trains on real + cached synthetic data every subsequent round.
"""

from typing import Any

import torch
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Subset,
    TensorDataset,
)

from src.client.fedavg import FedAvgClient


class UniformClient(FedAvgClient):

    def __init__(self, **commons):
        super().__init__(**commons)
        self._cache_x: torch.Tensor | None = None
        self._cache_y: torch.Tensor | None = None

    # ─── FL-bench protocol ────────────────────────────────────────────────

    def set_parameters(self, package: dict[str, Any]):
        super().set_parameters(package)
        syn_x = package.get("syn_x")
        syn_y = package.get("syn_y")
        # Cache on first receipt only
        if self._cache_x is None and syn_x is not None and len(syn_x) > 0:
            self._cache_x = syn_x.cpu()
            self._cache_y = syn_y.cpu()
            print(
                f"  [Uniform client {self.client_id}] "
                f"cache received: {len(self._cache_x)} images"
            )

    # ─── Main fit ─────────────────────────────────────────────────────────

    def fit(self):
        train_indices = list(self.trainset.indices)
        if len(train_indices) == 0:
            return

        if self._cache_x is not None:
            self._train_with_augmented(train_indices, self._cache_x, self._cache_y)
        else:
            self._train_on_indices(train_indices)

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
