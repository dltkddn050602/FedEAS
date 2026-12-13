from typing import Any

import torch
import torch.nn.functional as F

from src.client.fedavg import FedAvgClient


class FedMixClient(FedAvgClient):
    def __init__(self, **commons):
        super().__init__(**commons)
        self.mean_data: torch.Tensor | None = None
        self.mean_targets: torch.Tensor | None = None
        self.mixup_lambda = 0.05

    def set_parameters(self, package: dict[str, Any]):
        super().set_parameters(package)
        self.mixup_lambda = float(package.get("mixup_lambda", self.mixup_lambda))
        mean_data = package.get("mean_data")
        mean_targets = package.get("mean_targets")
        self.mean_data = None if mean_data is None else mean_data.to(self.device)
        self.mean_targets = (
            None if mean_targets is None else mean_targets.to(self.device)
        )

    def _sample_mean_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mean_data is None or self.mean_targets is None:
            raise RuntimeError("FedMix requires mean augmented data from the server.")
        sample_count = self.mean_data.shape[0]
        if sample_count == 0:
            raise RuntimeError("FedMix received an empty mean augmented dataset.")
        indices = torch.randint(sample_count, (batch_size,), device=self.device)
        return self.mean_data[indices], self.mean_targets[indices]

    @staticmethod
    def _soft_cross_entropy(
        logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if targets.dim() == 1:
            return F.cross_entropy(logits, targets.long())
        log_probs = F.log_softmax(logits, dim=1)
        return -(targets.to(logits.dtype) * log_probs).sum(dim=1).mean()

    def _fedmix_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lam = self.mixup_lambda
        xg, yg = self._sample_mean_batch(x.shape[0])
        x_base = ((1.0 - lam) * x).detach().requires_grad_(True)

        logits = self.model(x_base)
        ce_sum = F.cross_entropy(logits, y, reduction="sum")
        ce_mean = ce_sum / x.shape[0]
        grad_x = torch.autograd.grad(
            ce_sum, x_base, create_graph=True, retain_graph=True
        )[0]
        derivative_term = (grad_x * xg).flatten(start_dim=1).sum(dim=1).mean()
        external_loss = self._soft_cross_entropy(logits, yg)

        return (1.0 - lam) * ce_mean + lam * external_loss + lam * derivative_term

    def _naivemix_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lam = self.mixup_lambda
        xg, yg = self._sample_mean_batch(x.shape[0])
        logits = self.model((1.0 - lam) * x + lam * xg)
        local_loss = F.cross_entropy(logits, y)
        external_loss = self._soft_cross_entropy(logits, yg)
        return (1.0 - lam) * local_loss + lam * external_loss

    def _localmix_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lam = self.mixup_lambda
        indices = torch.randperm(x.shape[0], device=self.device)
        logits = self.model((1.0 - lam) * x + lam * x[indices])
        return (1.0 - lam) * F.cross_entropy(logits, y) + lam * F.cross_entropy(
            logits, y[indices]
        )

    def fit(self):
        self.model.train()
        self.dataset.train()
        variant = self.args.fedmix.variant.lower()
        global_params = None
        if self.args.fedmix.mu > 0:
            global_params = [w_t.detach().clone() for w_t in self.model.parameters()]

        for _ in range(self.local_epoch):
            for x, y in self.trainloader:
                if len(x) <= 1:
                    continue

                x, y = x.to(self.device), y.to(self.device)
                if variant == "fedmix":
                    loss = self._fedmix_loss(x, y)
                elif variant == "naivemix":
                    loss = self._naivemix_loss(x, y)
                elif variant == "localmix":
                    loss = self._localmix_loss(x, y)
                else:
                    raise ValueError(f"Unsupported FedMix variant: {variant}")

                self.optimizer.zero_grad()
                loss.backward()
                if global_params is not None:
                    for w, w_t in zip(self.model.parameters(), global_params):
                        if w.requires_grad and w.grad is not None:
                            w.grad.data += self.args.fedmix.mu * (w.data - w_t.data)
                self.optimizer.step()

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
