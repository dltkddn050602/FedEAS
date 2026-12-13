# FedEAS: WHERE to Generate Matters

Official code for **"WHERE to Generate Matters: Budget-Aware Synthetic Augmentation for Label Skewed Federated Learning"** ([arXiv:2607.06616](https://arxiv.org/abs/2607.06616)).

> **Note:** This paper was submitted to ACCV 2026 and has since been withdrawn. It is available as an arXiv preprint and is not published at ACCV.

Label skew in federated learning (FL) causes client drift and lowers global accuracy. Synthetic data can reduce this imbalance, but fully balancing every client costs a lot of generation. **FedEAS** gives each client an *entropy-adaptive per-class generation budget*, computed from its local label distribution only. The budget decides both **how much** each client generates and **where** (which classes) the samples go. The total generation budget follows from the per-client budgets instead of being fixed in advance.

FedEAS recovers most of the accuracy gain of full class balancing with a 94.1% smaller generation budget. At the same total budget, it beats Uniform allocation by up to 18.82% on CIFAR-10 and CIFAR-100.

## Method in one formula

For client $k$ with $N_k$ samples over $C$ classes, $\bar n_k = N_k / C$ and normalized label entropy $\tilde H_k \in [0, 1]$:

$$\text{cap}_k = \left\lfloor \bar n_k^{\,\gamma}\,(1 - \tilde H_k)\,\beta \right\rfloor$$

For each class $c$ with local count $n_c$:

| local count | samples generated |
|---|---|
| $n_c = 0$ (missing) | $\text{cap}_k$ |
| $0 < n_c \le \text{cap}_k$ (scarce) | $\text{cap}_k - n_c$ |
| $n_c > \text{cap}_k$ | 0 |

Samples are drawn from a class-conditional DDPM the first time a client is selected. They are cached and replayed with the real data in every later round. The paper uses $\gamma = 0.5$ and $\beta = 12$. The implementation is in [`src/client/fedeas.py`](src/client/fedeas.py).

## Repository layout

```
main.py                  entry point (Hydra)
generate_data.py         Dirichlet label-skew partitioning
config/defaults.yaml     shared settings + per-method hyperparameters used in the paper
scripts/
  train_ddpm.py          train the class-conditional DDPM generator
  run_table1.sh          reproduce Table 1
src/server/, src/client/
  fedeas.py              FedEAS (proposed)
  uniform.py             Uniform allocation, matched budget
  missing_only.py        Missing-only allocation, matched budget
  deficit_prop.py        deficit-proportional allocation (shared base of missing_only)
  fedavg.py fedprox.py scaffold.py moon.py fedgen.py fedmix.py   FL baselines
src/utils/ddpm.py        class-conditional DDPM (on top of denoising-diffusion-pytorch)
```

This code builds on [FL-bench](https://github.com/KarhouTam/FL-bench). Only the methods used in the paper are kept.

## Setup

```bash
conda create -n fedeas python=3.11 -y
conda activate fedeas
pip install -r requirements.txt
```

### Generator checkpoints

FedEAS, Uniform and Missing-only draw samples from a class-conditional DDPM that is trained once, centrally, before FL starts. Download the checkpoints from the [Releases](../../releases) page and put them here:

```
checkpoints/ddpm/cifar10.pt
checkpoints/ddpm/cifar100.pt
```

You can also train them yourself (300k steps, batch size 128, about 36M parameters):

```bash
python scripts/train_ddpm.py --dataset cifar10
python scripts/train_ddpm.py --dataset cifar100
```

The released CIFAR-10 checkpoint holds the EMA weights of the paper's generator. `train_ddpm.py` saves the raw model weights.

## Quick start

```bash
# 1. Partition CIFAR-10 into 20 clients with Dir(0.1) label skew (downloads CIFAR-10 on first use)
python generate_data.py -d cifar10 -a 0.1 -cn 20 --seed 42 -sp sample -tr 0.25 -ms 10 -pd 0

# 2. Run FedEAS
python main.py method=fedeas dataset.name=cifar10 common.join_ratio=0.5 \
    fedeas.ddpm_model_path=checkpoints/ddpm/cifar10.pt

# Matched-budget baselines: set the budget to the FedEAS total for the same setting
python main.py method=uniform      uniform.total_budget=13435 uniform.ddpm_model_path=checkpoints/ddpm/cifar10.pt
python main.py method=missing_only missing_only.budget=13435  missing_only.ddpm_model_path=checkpoints/ddpm/cifar10.pt
```

Any key in [`config/defaults.yaml`](config/defaults.yaml) can be overridden on the command line, for example `fedeas.beta=8 common.global_epoch=100`. Results go to `out/<method>/<dataset>/<timestamp>/`, with logs, per-round metrics and generated images.

## Reproducing Table 1

```bash
bash scripts/run_table1.sh                                   # all settings and methods, seed 42
METHODS="fedeas uniform" SETTINGS="c10_k20_a0.1" bash scripts/run_table1.sh
SEEDS="42 1 2" bash scripts/run_table1.sh                    # multi-seed (partition seed)
```

Shared setup: ResNet-18 (ImageNet-pretrained), SGD (lr 1e-3, momentum 1e-4, weight decay 1e-5), 200 rounds, 10 local epochs, batch size 64, 25% of each client's data held out for testing. Per-setting values:

| setting | dataset | K | α | clients/round | matched budget | FedEAS β |
|---|---|---|---|---|---|---|
| `c10_k20_a0.05`  | CIFAR-10  | 20  | 0.05 | 10 | 18,080 | 12 |
| `c10_k20_a0.1`   | CIFAR-10  | 20  | 0.1  | 10 | 13,435 | 12 |
| `c10_k20_a0.3`   | CIFAR-10  | 20  | 0.3  | 10 | 5,675  | 12 |
| `c10_k100_a0.05` | CIFAR-10  | 100 | 0.05 | 10 | 36,697 | 12 |
| `c10_k100_a0.1`  | CIFAR-10  | 100 | 0.1  | 10 | 33,650 | 12 |
| `c10_k100_a0.3`  | CIFAR-10  | 100 | 0.3  | 10 | 15,666 | 12 |
| `c100_k20_a0.1`  | CIFAR-100 | 20  | 0.1  | 10 | 29,639 | 8  |
| `c100_k100_a0.1` | CIFAR-100 | 100 | 0.1  | 10 | 74,005 | 12 |

The matched budget is the total number of samples FedEAS generates in that setting. Uniform and Missing-only spend exactly this many samples.

Baseline hyperparameters: FedProx μ=1.0, SCAFFOLD global lr 1.0, MOON τ=0.5 and μ=5, FedMix λ=0.05, FedGen as in [`config/defaults.yaml`](config/defaults.yaml).

## Citation

```bibtex
@misc{lee2026where,
  title         = {WHERE to Generate Matters: Budget-Aware Synthetic Augmentation for Label Skewed Federated Learning},
  author        = {Lee, Sangwoo and Park, Sunghwan and Lee, Jaewoo},
  year          = {2026},
  eprint        = {2607.06616},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.06616}
}
```

## Acknowledgements and license

This repository is built on [FL-bench](https://github.com/KarhouTam/FL-bench) and is released under the same GNU GPL v3.0 license (see [`LICENSE`](LICENSE)). The DDPM generator uses [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
