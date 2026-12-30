# Positive-Pair Distance Schedules Temperature in Contrastive Learning Without a Grid Search

**[Read the paper (PDF)](main.pdf)**

Contrastive learning usually depends on a temperature chosen by grid search.
This work treats that temperature as the scale at which InfoNCE reads the
embedding geometry, then sets it from the distance between two augmented views
of the same image. The resulting schedule adapts as representations become more
structured, avoiding a separate temperature sweep while remaining competitive
with well-tuned static choices.

This repository holds the code behind the experiments: one SimCLR pipeline, the
compared temperature rules, the evaluation metrics, and the two-dimensional
diagnostics that check the assumptions of the mean-field model.

## Contents

| file | what it does |
| --- | --- |
| `main.py` | trains one ResNet-18 with one temperature rule; runs the paper sweeps |
| `metrics.py` | kNN readout, logistic-regression probe, RankMe and effective rank, many/medium/few splits |
| `alignment_uniformity_circle.py` | two-dimensional CIFAR-10 runs on the circle, checks A1 and A2, Figure-3-style densities |
| `plot_paper_figures.py` | Figure 2 and Figure 6 from the run logs |

## Install

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

A CUDA GPU is used when available; the code also runs on Apple MPS and on the
CPU, BF16 autocast is enabled only on CUDA.

## Datasets

- **CIFAR-10, CIFAR-100** are downloaded by `torchvision` into `data/`.
- **CIFAR100-LT** is built from the CIFAR-100 training split, so it needs no
  separate download. It follows Cao et al. (2019): class `c` keeps
  `int(500 * 0.01 ** (c / 99))` images, drawn from a seed-0 shuffle of its
  indices, which gives 10,847 training images with imbalance factor 0.01. The
  test split stays the full CIFAR-100 test set.
- **ImageNet-100** is read from the `clane9/imagenet-100` dataset of the
  Hugging Face Hub (`datasets` package) and cached under `data/imagenet100`.

## One run

```
python3 main.py --dataset cifar100 --schedule pps --epochs 200
python3 main.py --dataset cifar100 --schedule static --initial-temperature 0.2 --epochs 200
python3 main.py --dataset cifar100_lt --schedule cosine --epochs 2000
python3 main.py --dataset imagenet100 --schedule pps --epochs 100
```

Every run writes `results/<run name>/`:

- `metrics.jsonl` — one JSON record per logged step (every 10 steps) and per
  evaluation;
- `configuration.json` — dataset, schedule settings, optimiser, architecture;
- `checkpoint.pt` — model, optimiser and learning-rate state at the last
  evaluation.

A smoke test that finishes in a minute on a CPU:

```
python3 main.py --dataset cifar10 --schedule pps --data-fraction 0.01 \
    --epochs 1 --steps-per-epoch 5 --probe-samples 256 --evaluation-samples 128 --device cpu
```

| flag | default | meaning |
| --- | --- | --- |
| `--schedule` | `pps` | `static`, `cosine`, `macl`, `dystress`, `qiu`, `pps` |
| `--epochs` | 100 | 100 for CIFAR-10 and ImageNet-100, 200 for CIFAR-100, 2000 for CIFAR100-LT |
| `--initial-temperature` | 0.2 static, 0.5 otherwise | starting temperature |
| `--pps-alpha` | 1.0 | multiplier on the positive-pair scale in PPS |
| `--evaluation-every` | 10 | epochs between kNN evaluations |
| `--evaluation-samples` | 5000 | images for the kNN memory and query sets |
| `--probe-samples` | 0 | images for the probe; 0 uses all training images |
| `--cosine-temperature-min/max/period` | per dataset | Kukleva et al. settings, see below |

## Sweeps behind the tables

```
python3 main.py --dataset cifar10 --sweep paper --epochs 100
python3 main.py --dataset cifar100 --sweep paper --epochs 200
python3 main.py --dataset cifar100_lt --sweep long_tail --epochs 2000
python3 main.py --dataset imagenet100 --sweep paper --epochs 100
```

`paper` is the six static temperatures plus the five adaptive schedules, with no
configuration repeated, and `long_tail` is the three runs of Table IV. A
finished run is skipped, so an interrupted sweep can be restarted with the same
command. `--print-sweep <name>` prints the equivalent one-run commands.

## Setup

The encoder is a ResNet-18 trained from scratch, with a 3×3 stride-one
convolution and no max-pooling for the 32×32 datasets and the standard stem for
ImageNet-100, followed by a projector `512 → 512 → 128` with a ReLU and an `L2`
normalisation of its output. Augmentations are a random resized crop with scale
in `[0.2, 1.0]`, a horizontal flip, a colour jitter of strength `(0.4, 0.4, 0.4,
0.1)` with probability 0.8, and a grayscale conversion with probability 0.2.
Optimisation is SGD with learning rate `0.05`, momentum `0.9`, weight decay
`5e-4`, batch size 256, and a cosine-annealed learning rate over the run.

The compared rules:

| schedule | temperature |
| --- | --- |
| `static` | constant `τ` |
| `cosine` | `τ(t) = τ_min + (τ_max − τ_min)(1 + cos(2πt/T))/2`, `T` = 200 on the CIFAR datasets with `[0.1, 0.5]`, `T` = 400 on CIFAR100-LT with `[0.1, 1]` (Kukleva et al.) |
| `macl` | `τ = 0.1 (1 + 0.5 A)` with `A` the batch alignment, plus the detached gradient compensation (Huang et al.) |
| `dystress` | per-pair `τ_ij` a cosine function of the similarity, clamped to `[0.07, 0.2]` (Manna et al.) |
| `qiu` | per-anchor `τ_i` driven by the entropy of the anchor's softmax, initial 0.1, clamped to `[0.05, 0.7]`, robustness radius 0.3 (Qiu et al.) |
| `pps` | `σ = α · d_eff`, so `τ = α² · d_eff²` (mean squared distance `p` between the two views when `α = 1`), floored at `1e-4` for numerical stability |

## Metrics

Each evaluation reads the representation with a `k`-nearest-neighbour vote with
`k = 20` on 5000 training images against 5000 test images, and with a
multinomial logistic regression trained to convergence on all training images
(standardised features, full-batch L-BFGS, the `L2` penalty of scikit-learn's
default `C = 1`). On CIFAR100-LT the kNN accuracy is also reported over the
many, medium and few classes, and the code logs RankMe and the effective rank of
the representation and of the embeddings.

Indicative cost on one A100: a 100-epoch CIFAR-10 run takes well under an hour,
a 200-epoch CIFAR-100 run about an hour, and a 2000-epoch CIFAR100-LT run
about half a day.

## Figures and diagnostics

```
python3 plot_paper_figures.py --results results --figures figures
```

draws Figure 2 (CIFAR-10: temperature, kNN, effective rank) and Figure 6
(CIFAR100-LT: kNN, probe, temperature) from the logs of the sweeps above.

```
python3 alignment_uniformity_circle.py --configurations static:0.2 pps:1.0 \
    --epochs 100 --data-fraction 0.1 --device cuda
```

trains the same objective with a two-dimensional projector and writes the
assumption checks of Appendix C (A1 cancellation ratio, the embeddings on the
circle with the batch mean, pair distances against an ideal uniform sample) plus
density panels in the style of Figure 3 of Wang & Isola (2020). Add `--video`
to render the corresponding MP4 files, which needs FFmpeg.

## Citation

```bibtex
@misc{kalinichenko2026positivepair,
  title  = {Positive-Pair Distance Schedules Temperature in Contrastive Learning Without a Grid Search},
  author = {Kalinichenko, Vladislav and Lukmanov, Rustam A.},
  year   = {2026}
}
```
