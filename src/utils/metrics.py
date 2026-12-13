import numpy as np
import torch
from sklearn import metrics


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    elif isinstance(x, list):
        return np.array(x)
    elif isinstance(x, np.ndarray):
        return x
    else:
        raise TypeError(f"Unsupported type: {type(x)}")


class Metrics:
    def __init__(self, loss=None, predicts=None, targets=None):
        self._loss = loss if loss is not None else 0.0
        self._targets = targets if targets is not None else []
        self._predicts = predicts if predicts is not None else []
        self._per_client_accs: list[float] = []  # per-client accuracy for mean computation

    def update(self, other):
        if other is not None:
            preds = to_numpy(other._predicts)
            tgts = to_numpy(other._targets)
            self._predicts.extend(preds)
            self._targets.extend(tgts)
            self._loss += other._loss
            if len(tgts) > 0:
                # Compute per-client accuracy from already-converted numpy arrays
                acc = metrics.accuracy_score(tgts, preds) * 100
                self._per_client_accs.append(acc)

    def _calculate(self, metric, **kwargs):
        return metric(self._targets, self._predicts, **kwargs)

    @property
    def loss(self):
        if len(self._targets) > 0:
            return self._loss / len(self._targets)
        else:
            return 0.0

    @property
    def macro_precision(self):
        score = self._calculate(
            metrics.precision_score, average="macro", zero_division=0
        )
        return score * 100

    @property
    def macro_recall(self):
        score = self._calculate(metrics.recall_score, average="macro", zero_division=0)
        return score * 100

    @property
    def micro_precision(self):
        score = self._calculate(
            metrics.precision_score, average="micro", zero_division=0
        )
        return score * 100

    @property
    def micro_recall(self):
        score = self._calculate(metrics.recall_score, average="micro", zero_division=0)
        return score * 100

    @property
    def accuracy(self):
        if self._per_client_accs:
            return sum(self._per_client_accs) / len(self._per_client_accs)
        if self.size == 0:
            return 0
        score = self._calculate(metrics.accuracy_score)
        return score * 100

    @property
    def corrects(self):
        return self._calculate(metrics.accuracy_score, normalize=False)

    @property
    def size(self):
        return len(self._targets)

    def __bool__(self):
        return len(self._targets) > 0 and len(self._predicts) > 0
