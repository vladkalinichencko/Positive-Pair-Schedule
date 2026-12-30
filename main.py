"""Positive-pair schedule (PPS) for the InfoNCE temperature.

Reference implementation of the training pipeline of the paper. One process
trains one SimCLR model with one temperature rule; the compared rules are the
static temperature, the cosine schedule of Kukleva et al., MACL of Huang et al.,
DySTreSS of Manna et al., iSogCLR of Qiu et al., and PPS.

Datasets: CIFAR-10, CIFAR-100, CIFAR100-LT (imbalance factor 0.01) and
ImageNet-100. See README.md for the command lines behind the tables.
"""

import argparse
import contextlib
import itertools
import json
import math
import random
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import metrics

DATASET_SPECS = {
    "cifar10": {
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "classes": 10,
        "image_size": 32,
    },
    "cifar100": {
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
        "classes": 100,
        "image_size": 32,
    },
    "cifar100_lt": {
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
        "classes": 100,
        "image_size": 32,
    },
    "imagenet100": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "classes": 100,
        "image_size": 224,
    },
}
ACTIVE_DATASETS = tuple(DATASET_SPECS)

SCHEDULES = ("static", "cosine", "macl", "dystress", "qiu", "pps")

BF16_DTYPE = torch.bfloat16
BATCH_SIZE = 256
FEATURE_DIMENSION = 128
LEARNING_RATE = 0.05
WEIGHT_DECAY = 0.0005
SGD_MOMENTUM = 0.9
RANDOM_SEED = 0
LOG_EVERY_STEPS = 10
DEFAULT_DATA_WORKERS = 4

STATIC_TEMPERATURES = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)
DEFAULT_STATIC_TEMPERATURE = 0.2
DEFAULT_INITIAL_TEMPERATURE = 0.5
DEFAULT_PPS_ALPHA = 1.0
# Numerical floor preventing division-by-zero / extreme logit overflow if views collapse;
# well below normal SimCLR temperatures (0.05-2.0) so standard runs are unaffected.
PPS_TEMPERATURE_MINIMUM = 1e-4

# Kukleva et al. use tau in [0.1, 0.5] with period 200 on the CIFAR datasets and
# tau in [0.1, 1] with period 400 on CIFAR100-LT, where the period is one full
# cosine cycle of tau(t) = tau_min + (tau_max - tau_min) * (1 + cos(2 pi t / T)) / 2.
COSINE_SETTINGS = {
    "cifar10": (0.1, 0.5, 200),
    "cifar100": (0.1, 0.5, 200),
    "cifar100_lt": (0.1, 1.0, 400),
    "imagenet100": (0.1, 0.5, 200),
}

MACL_BASE_TEMPERATURE = 0.1
MACL_ALIGNMENT_SCALE = 0.5
MACL_INITIAL_ALIGNMENT = 0.0

DYSTRESS_TEMPERATURE_MINIMUM = 0.07
DYSTRESS_TEMPERATURE_MAXIMUM = 0.2

QIU_INITIAL_TEMPERATURE = 0.1
QIU_TEMPERATURE_MINIMUM = 0.05
QIU_TEMPERATURE_MAXIMUM = 0.7
QIU_RHO = 0.3
QIU_TEMPERATURE_LEARNING_RATE = 0.01
QIU_TEMPERATURE_MOMENTUM = 0.9
QIU_LOSS_MOMENTUM = 0.9

# CIFAR100-LT of Cao et al. (2019): class c keeps int(500 * 0.01 ** (c / 99)) images.
LONG_TAIL_IMBALANCE = 0.01
LONG_TAIL_SEED = 0

SWEEPS = {
    "static": [
        {
            "schedule": "static",
            "initial_temperature": temperature,
        }
        for temperature in STATIC_TEMPERATURES
    ],
    "schedules": [
        {
            "schedule": schedule,
        }
        for schedule in ("cosine", "macl", "dystress", "qiu", "pps")
    ],
    "long_tail": [
        {
            "schedule": "static",
            "initial_temperature": 0.2,
        },
        {
            "schedule": "cosine",
        },
        {
            "schedule": "pps",
        },
    ],
}
SWEEPS["paper"] = SWEEPS["static"] + SWEEPS["schedules"]


@dataclass(frozen=True)
class EnvironmentSettings:
    dataset: str
    data_directory: Path
    output_directory: Path
    data_fraction: float
    number_of_workers: int
    batch_size: int
    seed: int


@dataclass(frozen=True)
class TrainingHyperparameters:
    schedule: str
    epochs: int
    initial_temperature: float
    pps_alpha: float
    cosine_temperature_minimum: float
    cosine_temperature_maximum: float
    cosine_period: float
    steps_per_epoch: int | None
    evaluation_every: int
    evaluation_samples: int
    probe_samples: int


@dataclass(frozen=True)
class DatasetLoaders:
    training: DataLoader
    memory: DataLoader
    validation: DataLoader
    probe: DataLoader


@dataclass(frozen=True)
class TrainingTools:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    learning_rate_scheduler: torch.optim.lr_scheduler.LRScheduler
    individualized_temperature_loss: "IndividualizedTemperatureLoss | None"


@dataclass
class TrainingRuntime:
    environment: EnvironmentSettings
    hyperparameters: TrainingHyperparameters
    loaders: DatasetLoaders
    tools: TrainingTools
    bandwidth_scheduler: "BandwidthScheduler"
    experiment_logger: "ExperimentLogger"
    device: torch.device
    parameter_count: int
    global_step: int = 0


def describe_schedule(hyperparameters: TrainingHyperparameters):
    schedule = hyperparameters.schedule

    if schedule == "cosine":
        schedule_configuration = {
            "temperature_minimum": hyperparameters.cosine_temperature_minimum,
            "temperature_maximum": hyperparameters.cosine_temperature_maximum,
            "temperature_period": hyperparameters.cosine_period,
        }

    elif schedule == "macl":
        schedule_configuration = {
            "base_temperature": MACL_BASE_TEMPERATURE,
            "alignment_scale": MACL_ALIGNMENT_SCALE,
            "initial_alignment": MACL_INITIAL_ALIGNMENT,
        }

    elif schedule == "dystress":
        schedule_configuration = {
            "temperature_minimum": DYSTRESS_TEMPERATURE_MINIMUM,
            "temperature_maximum": DYSTRESS_TEMPERATURE_MAXIMUM,
        }

    elif schedule == "qiu":
        schedule_configuration = {
            "initial_temperature": QIU_INITIAL_TEMPERATURE,
            "temperature_minimum": QIU_TEMPERATURE_MINIMUM,
            "temperature_maximum": QIU_TEMPERATURE_MAXIMUM,
            "rho": QIU_RHO,
            "temperature_learning_rate": QIU_TEMPERATURE_LEARNING_RATE,
            "temperature_momentum": QIU_TEMPERATURE_MOMENTUM,
            "loss_momentum": QIU_LOSS_MOMENTUM,
        }

    elif schedule == "pps":
        schedule_configuration = {
            "initial_temperature": hyperparameters.initial_temperature,
            "alpha": hyperparameters.pps_alpha,
        }

    else:
        schedule_configuration = {
            "initial_temperature": hyperparameters.initial_temperature,
        }

    return schedule_configuration


class ExperimentLogger:
    def __init__(
        self,
        environment: EnvironmentSettings,
        hyperparameters: TrainingHyperparameters,
        run_name: str,
    ):
        self.run_name = run_name
        self.run_directory = environment.output_directory / run_name
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_directory / "metrics.jsonl"
        self.configuration_path = self.run_directory / "configuration.json"
        self.configuration = {
            "environment": {
                **asdict(environment),
                "data_directory": str(environment.data_directory),
                "output_directory": str(environment.output_directory),
            },
            "training": asdict(hyperparameters),
            "schedule_configuration": describe_schedule(hyperparameters),
            "architecture": "resnet18",
            "feature_dimension": FEATURE_DIMENSION,
            "batch_size": environment.batch_size,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "sgd_momentum": SGD_MOMENTUM,
            "knn_neighbours": metrics.KNN_NEIGHBOURS,
            "evaluation_samples": hyperparameters.evaluation_samples,
        }
        serialized_configuration = json.dumps(
            self.configuration,
            indent=2,
            sort_keys=True,
        )
        self.configuration_path.write_text(
            serialized_configuration,
            encoding="utf-8",
        )

    def log_metrics(self, step: int, metrics_values: dict[str, float]):
        record = {
            "step": step,
            **{name: float(value) for name, value in metrics_values.items()},
        }

        with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")


class IndividualizedTemperatureLoss(nn.Module):
    def __init__(self, sample_count: int):
        super().__init__()
        self.loss_moving_average = torch.zeros(sample_count, 1)
        self.learnable_temperature = torch.full(
            (sample_count, 1),
            QIU_INITIAL_TEMPERATURE,
        )
        self.temperature_gradient = torch.zeros(sample_count, 1)
        self.loss_momentum = 1.0

    def set_epoch(self, epoch: int):
        self.loss_momentum = 1.0 if epoch == 0 else QIU_LOSS_MOMENTUM

    def forward(
        self,
        first_embeddings: torch.Tensor,
        second_embeddings: torch.Tensor,
        sample_indices: torch.Tensor,
    ):
        normalized_first = F.normalize(first_embeddings.float(), dim=1)
        normalized_second = F.normalize(second_embeddings.float(), dim=1)

        batch_size = normalized_first.shape[0]
        device = normalized_first.device
        sample_indices = sample_indices.long().cpu()

        first_to_first_similarity = normalized_first @ normalized_first.T
        second_to_second_similarity = normalized_second @ normalized_second.T
        first_to_second_similarity = normalized_first @ normalized_second.T
        second_to_first_similarity = normalized_second @ normalized_first.T

        self_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        first_to_first_similarity = first_to_first_similarity.masked_fill(self_mask, -1e9)
        second_to_second_similarity = second_to_second_similarity.masked_fill(self_mask, -1e9)

        first_anchor_logits = torch.cat(
            [first_to_second_similarity, first_to_first_similarity],
            dim=1,
        )
        second_anchor_logits = torch.cat(
            [second_to_first_similarity, second_to_second_similarity],
            dim=1,
        )

        positive_labels = F.one_hot(
            torch.arange(batch_size, device=device),
            num_classes=2 * batch_size,
        )
        negative_mask = 1.0 - positive_labels

        sample_temperature = self.learnable_temperature[sample_indices].to(device)

        first_negative_exponentials = torch.exp(first_anchor_logits / sample_temperature) * negative_mask
        second_negative_exponentials = torch.exp(second_anchor_logits / sample_temperature) * negative_mask

        previous_loss_average = self.loss_moving_average[sample_indices].to(device)
        first_loss_average = (
            (1.0 - self.loss_momentum) * previous_loss_average
            + self.loss_momentum
            * first_negative_exponentials.sum(dim=1, keepdim=True)
            / (2 * (batch_size - 1))
        )
        second_loss_average = (
            (1.0 - self.loss_momentum) * previous_loss_average
            + self.loss_momentum
            * second_negative_exponentials.sum(dim=1, keepdim=True)
            / (2 * (batch_size - 1))
        )

        first_loss_average = first_loss_average.clamp_min(1e-8)
        second_loss_average = second_loss_average.clamp_min(1e-8)

        self.loss_moving_average[sample_indices] = (
            first_loss_average.detach().cpu() + second_loss_average.detach().cpu()
        ) / 2.0

        first_negative_weights = (first_negative_exponentials / first_loss_average).detach()
        second_negative_weights = (second_negative_exponentials / second_loss_average).detach()

        first_weighted_negative_similarity = (
            first_negative_weights * first_anchor_logits
        ).sum(dim=1, keepdim=True) / (2 * (batch_size - 1))
        second_weighted_negative_similarity = (
            second_negative_weights * second_anchor_logits
        ).sum(dim=1, keepdim=True) / (2 * (batch_size - 1))

        first_positive_similarity = first_to_second_similarity.diagonal().view(-1, 1)
        second_positive_similarity = second_to_first_similarity.diagonal().view(-1, 1)

        first_loss = first_weighted_negative_similarity - first_positive_similarity
        second_loss = second_weighted_negative_similarity - second_positive_similarity
        loss = 0.5 * (first_loss + second_loss).mean()

        first_temperature_gradient = (
            first_loss_average.log()
            + QIU_RHO
            - (
                first_negative_weights * (first_anchor_logits / sample_temperature).detach()
            ).sum(dim=1, keepdim=True)
            / (2 * (batch_size - 1))
        )
        second_temperature_gradient = (
            second_loss_average.log()
            + QIU_RHO
            - (
                second_negative_weights * (second_anchor_logits / sample_temperature).detach()
            ).sum(dim=1, keepdim=True)
            / (2 * (batch_size - 1))
        )

        temperature_gradient = 0.5 * (
            first_temperature_gradient + second_temperature_gradient
        )
        previous_temperature_gradient = self.temperature_gradient[sample_indices]
        updated_temperature_gradient = (
            (1.0 - QIU_TEMPERATURE_MOMENTUM) * previous_temperature_gradient
            + QIU_TEMPERATURE_MOMENTUM * temperature_gradient.detach().cpu()
        )
        updated_temperature = (
            self.learnable_temperature[sample_indices]
            - QIU_TEMPERATURE_LEARNING_RATE * updated_temperature_gradient
        ).clamp(
            min=QIU_TEMPERATURE_MINIMUM,
            max=QIU_TEMPERATURE_MAXIMUM,
        )

        self.temperature_gradient[sample_indices] = updated_temperature_gradient
        self.learnable_temperature[sample_indices] = updated_temperature

        metrics_values = {
            "schedule/applied_sigma": sample_temperature.mean().sqrt().item(),
            "schedule/applied_temperature": sample_temperature.mean().item(),
            "qiu/temperature_min": updated_temperature.min().item(),
            "qiu/temperature_mean": updated_temperature.mean().item(),
            "qiu/temperature_max": updated_temperature.max().item(),
            "qiu/temperature_gradient_mean": updated_temperature_gradient.mean().item(),
            "qiu/loss_moving_average_mean": self.loss_moving_average[sample_indices].mean().item(),
        }

        return loss, metrics_values


class BandwidthScheduler:
    def __init__(self, hyperparameters: TrainingHyperparameters):
        self.hyperparameters = hyperparameters
        self.sigma = math.sqrt(hyperparameters.initial_temperature)

    def current_temperature(self):
        temperature = self.sigma**2

        return temperature

    def update_after_batch(self, formula_metrics: dict[str, float]):
        schedule = self.hyperparameters.schedule

        if schedule == "pps":
            next_temperature = max(
                formula_metrics["formula/pps/temperature"],
                PPS_TEMPERATURE_MINIMUM,
            )
            raw_next_sigma = math.sqrt(next_temperature)

        else:
            raw_next_sigma = self.sigma

        self.sigma = raw_next_sigma


class TwoViews(Dataset):
    def __init__(self, source: Dataset, transform):
        self.source = source
        self.transform = transform

    def __len__(self):

        return len(self.source)

    def __getitem__(self, index):
        image, label = self.source[index]
        first_view = self.transform(image)
        second_view = self.transform(image)

        return first_view, second_view, label, index


class SingleView(Dataset):
    def __init__(self, source: Dataset, transform):
        self.source = source
        self.transform = transform

    def __len__(self):

        return len(self.source)

    def __getitem__(self, index):
        image, label = self.source[index]
        transformed_image = self.transform(image)

        return transformed_image, label


class HuggingFaceMapDataset(Dataset):
    def __init__(self, source):
        self.source = source

    def __len__(self):

        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        image = item["image"].convert("RGB")
        label = int(item["label"])

        return image, label


class SimCLR(nn.Module):
    def __init__(self, use_imagenet_stem: bool):
        super().__init__()
        encoder = torchvision.models.resnet18(weights=None)

        if not use_imagenet_stem:
            encoder.conv1 = nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            encoder.maxpool = nn.Identity()

        encoder.fc = nn.Identity()

        self.encoder = encoder
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, FEATURE_DIMENSION),
        )

    def forward(self, images):
        representations = self.encoder(images)
        embeddings = self.projector(representations)

        return representations, embeddings


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train one SimCLR model with one temperature rule.",
    )
    parser.add_argument("--dataset", choices=ACTIVE_DATASETS, default="cifar10")
    parser.add_argument("--schedule", choices=SCHEDULES, default="pps")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--initial-temperature", "--initial_temperature", type=float)
    parser.add_argument("--pps-alpha", "--pps_alpha", type=float, default=DEFAULT_PPS_ALPHA)
    parser.add_argument("--cosine-temperature-min", "--cosine_temperature_min", type=float)
    parser.add_argument("--cosine-temperature-max", "--cosine_temperature_max", type=float)
    parser.add_argument("--cosine-period", "--cosine_period", type=float)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-directory", "--data_directory", type=Path, default=Path("data"))
    parser.add_argument("--output-directory", "--output_directory", type=Path, default=Path("results"))
    parser.add_argument("--data-fraction", "--data_fraction", type=float, default=1.0)
    parser.add_argument("--number-of-workers", "--number_of_workers", type=int, default=DEFAULT_DATA_WORKERS)
    parser.add_argument("--steps-per-epoch", "--steps_per_epoch", type=int)
    parser.add_argument("--evaluation-every", "--evaluation_every", type=int, default=10)
    parser.add_argument("--evaluation-samples", "--evaluation_samples", type=int, default=5000)
    parser.add_argument(
        "--probe-samples",
        "--probe_samples",
        type=int,
        default=0,
        help="training images for the linear probe, 0 trains it on all of them",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--sweep", choices=SWEEPS)
    parser.add_argument("--print-sweep", choices=SWEEPS)
    arguments = parser.parse_args()

    return arguments


def set_environment(arguments):
    environment = EnvironmentSettings(
        dataset=arguments.dataset,
        data_directory=arguments.data_directory,
        output_directory=arguments.output_directory,
        data_fraction=arguments.data_fraction,
        number_of_workers=arguments.number_of_workers,
        batch_size=arguments.batch_size,
        seed=arguments.seed,
    )
    validate_environment(environment)

    return environment


def set_hyperparameters(arguments, environment: EnvironmentSettings):
    cosine_defaults = COSINE_SETTINGS[environment.dataset]
    default_minimum, default_maximum, default_period = cosine_defaults

    if arguments.initial_temperature is None:
        if arguments.schedule == "static":
            initial_temperature = DEFAULT_STATIC_TEMPERATURE
        else:
            initial_temperature = DEFAULT_INITIAL_TEMPERATURE
    else:
        initial_temperature = arguments.initial_temperature

    hyperparameters = TrainingHyperparameters(
        schedule=arguments.schedule,
        epochs=arguments.epochs,
        initial_temperature=initial_temperature,
        pps_alpha=arguments.pps_alpha,
        cosine_temperature_minimum=(
            default_minimum
            if arguments.cosine_temperature_min is None
            else arguments.cosine_temperature_min
        ),
        cosine_temperature_maximum=(
            default_maximum
            if arguments.cosine_temperature_max is None
            else arguments.cosine_temperature_max
        ),
        cosine_period=(
            default_period if arguments.cosine_period is None else arguments.cosine_period
        ),
        steps_per_epoch=arguments.steps_per_epoch,
        evaluation_every=arguments.evaluation_every,
        evaluation_samples=arguments.evaluation_samples,
        probe_samples=arguments.probe_samples,
    )
    validate_hyperparameters(hyperparameters)

    return hyperparameters


def validate_environment(environment: EnvironmentSettings):
    if environment.dataset not in ACTIVE_DATASETS:
        raise ValueError(environment.dataset)

    if not 0 < environment.data_fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1]")

    if environment.number_of_workers < 0:
        raise ValueError("number_of_workers must be non-negative")

    if environment.batch_size < 2:
        raise ValueError("batch_size must be at least 2 for InfoNCE")


def validate_hyperparameters(hyperparameters: TrainingHyperparameters):
    if hyperparameters.schedule not in SCHEDULES:
        raise ValueError(hyperparameters.schedule)

    positive_values = (
        hyperparameters.epochs,
        hyperparameters.initial_temperature,
        hyperparameters.pps_alpha,
        hyperparameters.cosine_period,
        hyperparameters.evaluation_every,
        hyperparameters.evaluation_samples,
    )

    if min(positive_values) <= 0:
        raise ValueError("training hyperparameters must be positive")

    if hyperparameters.probe_samples < 0:
        raise ValueError("probe_samples must be non-negative")

    if hyperparameters.cosine_temperature_minimum > hyperparameters.cosine_temperature_maximum:
        raise ValueError("cosine temperature range is empty")


def print_sweep(sweep_name: str):
    for configuration in SWEEPS[sweep_name]:
        formatted_configuration = " ".join(
            f"--{name.replace('_', '-')} {value}"
            for name, value in configuration.items()
        )
        print(f"python3 main.py {formatted_configuration}")


def build_run_name(environment: EnvironmentSettings, hyperparameters: TrainingHyperparameters):
    schedule = hyperparameters.schedule

    if schedule == "cosine":
        schedule_suffix = (
            f"cosine_tau{hyperparameters.cosine_temperature_minimum:g}"
            f"-{hyperparameters.cosine_temperature_maximum:g}"
            f"_period{hyperparameters.cosine_period:g}"
        )

    elif schedule == "macl":
        schedule_suffix = (
            f"macl_tau{MACL_BASE_TEMPERATURE:g}"
            f"_alpha{MACL_ALIGNMENT_SCALE:g}"
        )

    elif schedule == "dystress":
        schedule_suffix = (
            f"dystress_tau{DYSTRESS_TEMPERATURE_MINIMUM:g}"
            f"-{DYSTRESS_TEMPERATURE_MAXIMUM:g}"
        )

    elif schedule == "qiu":
        schedule_suffix = (
            f"qiu_tau{QIU_INITIAL_TEMPERATURE:g}"
            f"_range{QIU_TEMPERATURE_MINIMUM:g}-{QIU_TEMPERATURE_MAXIMUM:g}"
            f"_rho{QIU_RHO:g}"
        )

    elif schedule == "pps":
        schedule_suffix = f"pps_alpha{hyperparameters.pps_alpha:g}"

    else:
        schedule_suffix = f"static_tau{hyperparameters.initial_temperature:g}"

    run_name = (
        f"{environment.dataset}_{schedule_suffix}"
        f"_e{hyperparameters.epochs}_s{environment.seed}"
    )

    return run_name


def select_device(requested_device: str):
    if requested_device != "auto":
        return torch.device(requested_device)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


@contextlib.contextmanager
def training_precision(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        with torch.autocast(device_type="cuda", dtype=BF16_DTYPE):
            yield

    else:
        yield


def set_reproducibility(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def load_torchvision_dataset(dataset_name: str, data_directory: Path, train: bool):
    if dataset_name == "cifar10":
        dataset_class = torchvision.datasets.CIFAR10

    else:
        dataset_class = torchvision.datasets.CIFAR100

    print(
        f"opening {dataset_name} {'train' if train else 'test'} in {data_directory}",
        flush=True,
    )
    dataset = dataset_class(root=data_directory, train=train, download=True)
    print(
        f"loaded {dataset_name} {'train' if train else 'test'} ({len(dataset)} samples)",
        flush=True,
    )

    return dataset


def load_cifar_splits(environment: EnvironmentSettings):
    torchvision_name = "cifar10" if environment.dataset == "cifar10" else "cifar100"
    training_dataset = load_torchvision_dataset(
        torchvision_name,
        environment.data_directory,
        train=True,
    )
    test_dataset = load_torchvision_dataset(
        torchvision_name,
        environment.data_directory,
        train=False,
    )

    return training_dataset, test_dataset


def select_long_tail_indices(training_targets: np.ndarray, class_count: int):
    long_tail_random = np.random.RandomState(LONG_TAIL_SEED)
    images_per_class = len(training_targets) / class_count
    selected_indices = []

    for class_index in range(class_count):
        class_size = int(
            images_per_class * LONG_TAIL_IMBALANCE ** (class_index / (class_count - 1.0))
        )
        class_indices = np.where(training_targets == class_index)[0]
        long_tail_random.shuffle(class_indices)
        selected_indices.extend(class_indices[:class_size].tolist())

    return selected_indices


def select_training_indices(environment: EnvironmentSettings, training_dataset):
    if environment.dataset == "cifar100_lt":
        class_count = DATASET_SPECS[environment.dataset]["classes"]
        indices = select_long_tail_indices(np.array(training_dataset.targets), class_count)

    else:
        indices = list(range(len(training_dataset)))

    if environment.data_fraction < 1:
        selected_count = max(1, int(len(indices) * environment.data_fraction))
        indices = sorted(select_random_subset_indices(indices, selected_count, seed=environment.seed))

    return indices


def select_random_subset_indices(indices: list[int], count: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    selected_indices = torch.randperm(len(indices), generator=generator)[:count].tolist()
    selected = [indices[index] for index in selected_indices]

    return selected


def load_imagenet_split(environment: EnvironmentSettings, split: str):
    from datasets import load_dataset

    cache_directory = environment.data_directory / "imagenet100"
    imagenet_split = load_dataset(
        "clane9/imagenet-100",
        split=split,
        streaming=False,
        cache_dir=str(cache_directory),
    )

    return HuggingFaceMapDataset(imagenet_split)


def load_datasets(environment: EnvironmentSettings):
    if environment.dataset == "imagenet100":
        training_source = load_imagenet_split(environment, "train")
        test_source = load_imagenet_split(environment, "validation")
        training_dataset = training_source
        test_dataset = test_source
        training_indices = list(range(len(training_dataset)))

        if environment.data_fraction < 1:
            selected_count = max(1, int(len(training_indices) * environment.data_fraction))
            training_indices = sorted(
                select_random_subset_indices(training_indices, selected_count, seed=environment.seed)
            )

    else:
        training_dataset, test_dataset = load_cifar_splits(environment)
        training_indices = select_training_indices(environment, training_dataset)

    selected_training_dataset = Subset(training_dataset, training_indices)

    return selected_training_dataset, test_dataset


def make_transforms(dataset_name: str):
    dataset_spec = DATASET_SPECS[dataset_name]
    image_size = dataset_spec["image_size"]

    normalization = T.Normalize(dataset_spec["mean"], dataset_spec["std"])

    training_transform = T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            normalization,
        ]
    )

    evaluation_transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            normalization,
        ]
    )

    return training_transform, evaluation_transform


def make_loaders(environment: EnvironmentSettings, hyperparameters: TrainingHyperparameters):
    training_dataset, test_dataset = load_datasets(environment)
    training_transform, evaluation_transform = make_transforms(environment.dataset)

    training_loader = DataLoader(
        TwoViews(training_dataset, training_transform),
        batch_size=environment.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=environment.number_of_workers,
        persistent_workers=environment.number_of_workers > 0,
    )

    evaluation_samples = hyperparameters.evaluation_samples
    memory_dataset = select_random_subset(training_dataset, evaluation_samples, seed=101)
    validation_dataset = select_random_subset(test_dataset, evaluation_samples, seed=202)

    if hyperparameters.probe_samples == 0:
        probe_dataset = training_dataset
    else:
        probe_dataset = select_random_subset(
            training_dataset,
            hyperparameters.probe_samples,
            seed=303,
        )

    memory_loader = DataLoader(
        SingleView(memory_dataset, evaluation_transform),
        batch_size=environment.batch_size,
    )
    validation_loader = DataLoader(
        SingleView(validation_dataset, evaluation_transform),
        batch_size=environment.batch_size,
    )
    probe_loader = DataLoader(
        SingleView(probe_dataset, evaluation_transform),
        batch_size=environment.batch_size,
    )
    dataset_loaders = DatasetLoaders(
        training=training_loader,
        memory=memory_loader,
        validation=validation_loader,
        probe=probe_loader,
    )

    return dataset_loaders


def select_random_subset(dataset: Dataset, count: int, seed: int):
    if count <= 0 or len(dataset) <= count:
        return dataset

    selected_indices = select_random_subset_indices(list(range(len(dataset))), count, seed)
    selected_dataset = Subset(dataset, sorted(selected_indices))

    return selected_dataset


def set_model(
    environment: EnvironmentSettings,
    hyperparameters: TrainingHyperparameters,
    dataset_loaders: DatasetLoaders,
    device: torch.device,
):
    use_imagenet_stem = environment.dataset == "imagenet100"
    model = SimCLR(use_imagenet_stem).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=SGD_MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    learning_rate_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        hyperparameters.epochs,
    )

    individualized_temperature_loss = None

    if hyperparameters.schedule == "qiu":
        individualized_temperature_loss = IndividualizedTemperatureLoss(
            sample_count=len(dataset_loaders.training.dataset),
        )

    training_tools = TrainingTools(
        model=model,
        optimizer=optimizer,
        learning_rate_scheduler=learning_rate_scheduler,
        individualized_temperature_loss=individualized_temperature_loss,
    )

    return training_tools


def setup_training(
    environment: EnvironmentSettings,
    hyperparameters: TrainingHyperparameters,
    device: torch.device,
):
    set_reproducibility(environment.seed)
    dataset_loaders = make_loaders(environment, hyperparameters)
    training_tools = set_model(environment, hyperparameters, dataset_loaders, device)
    bandwidth_scheduler = BandwidthScheduler(hyperparameters)
    run_name = build_run_name(environment, hyperparameters)
    experiment_logger = ExperimentLogger(environment, hyperparameters, run_name)
    parameter_count = sum((parameter.numel() for parameter in training_tools.model.parameters()))
    runtime = TrainingRuntime(
        environment=environment,
        hyperparameters=hyperparameters,
        loaders=dataset_loaders,
        tools=training_tools,
        bandwidth_scheduler=bandwidth_scheduler,
        experiment_logger=experiment_logger,
        device=device,
        parameter_count=parameter_count,
    )

    return runtime


def run_training(runtime: TrainingRuntime):
    print(
        f"training {runtime.experiment_logger.run_name} "
        f"({runtime.parameter_count / 1e6:.1f}M parameters) on {runtime.device}",
        flush=True,
    )

    for epoch in range(runtime.hyperparameters.epochs):
        print_epoch_status(runtime, epoch, "starting")
        train_epoch(runtime, epoch)
        runtime.tools.learning_rate_scheduler.step()

        completed_epoch = epoch + 1
        should_run_evaluation = (
            completed_epoch % runtime.hyperparameters.evaluation_every == 0
            or completed_epoch == runtime.hyperparameters.epochs
        )

        if should_run_evaluation:
            evaluate(runtime, epoch)
            save_checkpoint(runtime, epoch)

        print_epoch_status(runtime, epoch, "completed")


def print_epoch_status(runtime: TrainingRuntime, epoch: int, status: str):
    epoch_number = epoch + 1
    total_epochs = runtime.hyperparameters.epochs
    message = (
        f"{status} {runtime.experiment_logger.run_name} "
        f"epoch {epoch_number}/{total_epochs} "
        f"global_step={runtime.global_step}"
    )
    print(message, flush=True)


def train_epoch(runtime: TrainingRuntime, epoch: int):
    runtime.tools.model.train()

    if runtime.tools.individualized_temperature_loss is not None:
        runtime.tools.individualized_temperature_loss.set_epoch(epoch)

    epoch_batches = runtime.loaders.training
    steps_per_epoch = runtime.hyperparameters.steps_per_epoch

    if steps_per_epoch is not None:
        epoch_batches = itertools.islice(epoch_batches, steps_per_epoch)

    progress = tqdm(
        epoch_batches,
        desc=f"{runtime.experiment_logger.run_name} epoch {epoch + 1}/{runtime.hyperparameters.epochs}",
        leave=False,
    )

    for batch in progress:
        step_result = train_step(runtime, batch, epoch)

        if runtime.global_step % LOG_EVERY_STEPS == 0:
            log_training_step(runtime, step_result, epoch)

        progress.set_postfix(
            loss=f"{step_result['loss']:.3f}",
            temperature=f"{step_result['schedule_metrics']['schedule/applied_temperature']:.3f}",
        )

        runtime.global_step += 1


def train_step(runtime: TrainingRuntime, batch, epoch: int):
    first_view, second_view, _, sample_indices = batch
    first_view = first_view.to(runtime.device, non_blocking=True)
    second_view = second_view.to(runtime.device, non_blocking=True)
    runtime.tools.optimizer.zero_grad(set_to_none=True)

    with training_precision(runtime.device):
        _, first_embeddings = runtime.tools.model(first_view)
        _, second_embeddings = runtime.tools.model(second_view)
        loss, schedule_metrics = resolve_loss(
            runtime.hyperparameters,
            runtime.bandwidth_scheduler,
            first_embeddings,
            second_embeddings,
            sample_indices,
            runtime.tools.individualized_temperature_loss,
            epoch,
        )

    loss.backward()
    runtime.tools.optimizer.step()

    formula_metrics = calculate_formula_metrics(
        first_embeddings,
        second_embeddings,
        schedule_metrics["schedule/applied_sigma"],
        runtime.hyperparameters.pps_alpha,
    )
    runtime.bandwidth_scheduler.update_after_batch(formula_metrics)
    should_log = runtime.global_step % LOG_EVERY_STEPS == 0
    step_result = {
        "loss": loss.item(),
        "schedule_metrics": schedule_metrics,
        "formula_metrics": formula_metrics,
    }

    if should_log:
        step_result["effective_rank"] = metrics.effective_rank(
            torch.cat([first_embeddings, second_embeddings])
        )

    return step_result


def log_training_step(runtime: TrainingRuntime, step_result: dict, epoch: int):
    training_metrics = {
        "training/loss": step_result["loss"],
        "training/epoch": epoch + 1,
        **step_result["schedule_metrics"],
        **step_result["formula_metrics"],
        "quality/effective_rank": step_result["effective_rank"],
    }
    runtime.experiment_logger.log_metrics(runtime.global_step, training_metrics)


def evaluate(runtime: TrainingRuntime, epoch: int):
    class_count = DATASET_SPECS[runtime.environment.dataset]["classes"]
    memory_features = metrics.collect_features(
        runtime.tools.model,
        runtime.loaders.memory,
        runtime.device,
    )
    validation_features = metrics.collect_features(
        runtime.tools.model,
        runtime.loaders.validation,
        runtime.device,
    )
    probe_features = metrics.collect_features(
        runtime.tools.model,
        runtime.loaders.probe,
        runtime.device,
    )

    predictions = metrics.calculate_knn_predictions(
        memory_features,
        validation_features,
        class_count,
    )
    correct_predictions = (predictions == validation_features.labels).float()
    evaluation_metrics = {
        "quality/knn_accuracy": 100.0 * correct_predictions.mean().item(),
        "quality/linear_probe_accuracy": metrics.calculate_linear_probe_accuracy(
            probe_features,
            validation_features,
            class_count,
            runtime.device,
        ),
        "quality/rankme_representations": metrics.rankme(memory_features.representations),
        "quality/rankme_embeddings": metrics.rankme(memory_features.embeddings),
        "training/epoch": epoch + 1,
    }

    if runtime.environment.dataset == "cifar100_lt":
        split_masks = metrics.frequency_splits(
            probe_features.labels,
            validation_features.labels,
            class_count=class_count,
        )

        for split_name, split_mask in split_masks.items():
            if split_mask.any():
                evaluation_metrics[f"quality/knn_accuracy_{split_name}"] = (
                    100.0 * correct_predictions[split_mask].mean().item()
                )

    runtime.experiment_logger.log_metrics(runtime.global_step, evaluation_metrics)
    runtime.tools.model.train()


def save_checkpoint(runtime: TrainingRuntime, epoch: int):
    checkpoint_path = runtime.experiment_logger.run_directory / "checkpoint.pt"
    checkpoint = {
        "model": runtime.tools.model.state_dict(),
        "optimizer": runtime.tools.optimizer.state_dict(),
        "learning_rate_scheduler": runtime.tools.learning_rate_scheduler.state_dict(),
        "environment": asdict(runtime.environment),
        "hyperparameters": asdict(runtime.hyperparameters),
        "epoch": epoch,
        "global_step": runtime.global_step,
    }
    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


def resolve_loss(
    hyperparameters: TrainingHyperparameters,
    bandwidth_scheduler: BandwidthScheduler,
    first_embeddings: torch.Tensor,
    second_embeddings: torch.Tensor,
    sample_indices: torch.Tensor,
    individualized_temperature_loss: IndividualizedTemperatureLoss | None,
    epoch: int,
):
    geometry = calculate_normalized_geometry(first_embeddings, second_embeddings)
    schedule = hyperparameters.schedule

    if schedule in ("static", "pps"):
        temperature = bandwidth_scheduler.current_temperature()

        loss, logits = scalar_info_nce(
            geometry["similarity"],
            geometry["positive_indices"],
            geometry["self_mask"],
            temperature,
        )

        schedule_metrics = {
            "schedule/applied_sigma": bandwidth_scheduler.sigma,
            "schedule/applied_temperature": temperature,
        }

        return loss, schedule_metrics

    if schedule == "cosine":
        cosine_phase = (
            2.0
            * math.pi
            * epoch
            / hyperparameters.cosine_period
        )
        cosine_factor = 0.5 * (1.0 + math.cos(cosine_phase))
        temperature_minimum = hyperparameters.cosine_temperature_minimum
        temperature_maximum = hyperparameters.cosine_temperature_maximum
        temperature_range = temperature_maximum - temperature_minimum
        temperature = temperature_minimum + temperature_range * cosine_factor

        loss, logits = scalar_info_nce(
            geometry["similarity"],
            geometry["positive_indices"],
            geometry["self_mask"],
            temperature,
        )

        schedule_metrics = {
            "schedule/applied_sigma": math.sqrt(temperature),
            "schedule/applied_temperature": temperature,
            "cosine/phase": cosine_phase,
            "cosine/factor": cosine_factor,
            "cosine/temperature_minimum": temperature_minimum,
            "cosine/temperature_maximum": temperature_maximum,
            "cosine/temperature_period": hyperparameters.cosine_period,
        }

        return loss, schedule_metrics

    if schedule == "macl":
        positive_similarity = geometry["similarity"][
            geometry["row_indices"],
            geometry["positive_indices"],
        ].mean()

        alignment_difference = positive_similarity.item() - MACL_INITIAL_ALIGNMENT
        alignment_scale = MACL_ALIGNMENT_SCALE * alignment_difference
        temperature_multiplier = 1.0 + alignment_scale
        temperature = MACL_BASE_TEMPERATURE * temperature_multiplier

        logits = (
            geometry["similarity"] / temperature
        ).masked_fill(
            geometry["self_mask"],
            -torch.inf,
        )
        probabilities = torch.softmax(logits, dim=1)
        positive_probability = probabilities[
            geometry["row_indices"],
            geometry["positive_indices"],
        ]
        gradient_reweighting = 1.0 / (1.0 - positive_probability).clamp_min(1e-8)
        loss = (
            -gradient_reweighting.detach()
            * positive_probability.clamp_min(1e-12).log()
        ).mean()

        schedule_metrics = {
            "schedule/applied_sigma": math.sqrt(temperature),
            "schedule/applied_temperature": temperature,
            "macl/positive_similarity": positive_similarity.item(),
            "macl/alignment_difference": alignment_difference,
            "macl/temperature_multiplier": temperature_multiplier,
            "macl/positive_probability_mean": positive_probability.mean().item(),
            "macl/gradient_reweighting_mean": gradient_reweighting.mean().item(),
        }

        return loss, schedule_metrics

    if schedule == "dystress":
        pairwise_temperature, temperature_ramp = calculate_dystress_temperature(geometry["similarity"])

        loss, logits = pair_info_nce(
            geometry["similarity"],
            geometry["positive_indices"],
            geometry["self_mask"],
            pairwise_temperature,
        )

        mean_temperature = pairwise_temperature.mean()

        schedule_metrics = {
            "schedule/applied_sigma": mean_temperature.sqrt().item(),
            "schedule/applied_temperature": mean_temperature.item(),
            "dystress/ramp_mean": temperature_ramp.mean().item(),
            "dystress/temperature_min": pairwise_temperature.min().item(),
            "dystress/temperature_max": pairwise_temperature.max().item(),
        }

        return loss, schedule_metrics

    if schedule == "qiu":
        if individualized_temperature_loss is None:
            raise RuntimeError("the iSogCLR loss is not initialized")

        loss, schedule_metrics = individualized_temperature_loss(
            first_embeddings,
            second_embeddings,
            sample_indices,
        )

        return loss, schedule_metrics

    raise ValueError(schedule)


def scalar_info_nce(
    similarity: torch.Tensor,
    positive_indices: torch.Tensor,
    self_mask: torch.Tensor,
    temperature: float,
):
    logits = (similarity / temperature).masked_fill(self_mask, -torch.inf)
    loss = F.cross_entropy(logits, positive_indices)

    return loss, logits


def pair_info_nce(
    similarity: torch.Tensor,
    positive_indices: torch.Tensor,
    self_mask: torch.Tensor,
    temperature: torch.Tensor,
):
    logits = (similarity / temperature).masked_fill(self_mask, -torch.inf)
    loss = F.cross_entropy(logits, positive_indices)

    return loss, logits


def calculate_normalized_geometry(first_embeddings: torch.Tensor, second_embeddings: torch.Tensor):
    normalized_embeddings = F.normalize(
        torch.cat([first_embeddings, second_embeddings]).float(),
        dim=1,
    )

    batch_size = first_embeddings.shape[0]
    total_embeddings = normalized_embeddings.shape[0]

    row_indices = torch.arange(total_embeddings, device=normalized_embeddings.device)
    positive_indices = (row_indices + batch_size) % total_embeddings

    similarity = normalized_embeddings @ normalized_embeddings.T
    distance_squared = (2.0 - 2.0 * similarity).clamp_min(1e-08)
    distance = distance_squared.sqrt()

    self_mask = torch.eye(total_embeddings, dtype=torch.bool, device=normalized_embeddings.device)
    positive_mask = torch.zeros_like(self_mask)
    positive_mask[row_indices, positive_indices] = True
    negative_mask = ~(self_mask | positive_mask)

    geometry = {
        "normalized_embeddings": normalized_embeddings,
        "similarity": similarity,
        "distance_squared": distance_squared,
        "distance": distance,
        "row_indices": row_indices,
        "positive_indices": positive_indices,
        "self_mask": self_mask,
        "positive_mask": positive_mask,
        "negative_mask": negative_mask,
    }

    return geometry


def calculate_gaussian_weights(distance_squared: torch.Tensor, sigma: float, self_mask: torch.Tensor):
    unnormalized_weights = torch.exp(-distance_squared / (2.0 * sigma**2)).masked_fill(self_mask, 0.0)
    normalizing_sum = unnormalized_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    gaussian_weights = unnormalized_weights / normalizing_sum

    return gaussian_weights


def normalize_masked_weights(weights: torch.Tensor, mask: torch.Tensor):
    masked_weights = weights.masked_fill(~mask, 0.0)
    normalizing_sum = masked_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    normalized_weights = masked_weights / normalizing_sum

    return normalized_weights


@torch.no_grad()
def calculate_formula_metrics(
    first_embeddings: torch.Tensor,
    second_embeddings: torch.Tensor,
    applied_sigma: float,
    pps_alpha: float,
):
    geometry = calculate_normalized_geometry(first_embeddings, second_embeddings)

    gaussian_weights = calculate_gaussian_weights(
        geometry["distance_squared"],
        applied_sigma,
        geometry["self_mask"],
    )

    positive_gaussian_weights = normalize_masked_weights(gaussian_weights, geometry["positive_mask"])
    negative_gaussian_weights = normalize_masked_weights(gaussian_weights, geometry["negative_mask"])

    positive_centroids = positive_gaussian_weights @ geometry["normalized_embeddings"]
    negative_centroids = negative_gaussian_weights @ geometry["normalized_embeddings"]

    positive_geometry_vectors = positive_centroids - geometry["normalized_embeddings"]
    negative_geometry_vectors = geometry["normalized_embeddings"] - negative_centroids
    drift_vectors = positive_centroids - negative_centroids

    positive_geometry_squared = positive_geometry_vectors.norm(dim=1).square().mean()
    negative_geometry_squared = negative_geometry_vectors.norm(dim=1).square().mean()
    drift_norm = drift_vectors.norm(dim=1).mean()

    positive_pair_distance_squared = geometry["distance_squared"][
        geometry["row_indices"],
        geometry["positive_indices"],
    ]
    negative_pair_distance_squared = geometry["distance_squared"][geometry["negative_mask"]]

    raw_pps_sigma = pps_alpha * positive_geometry_squared.sqrt()
    raw_pps_temperature = raw_pps_sigma.square()

    formula_metrics = {
        "formula/p": positive_pair_distance_squared.mean().item(),
        "formula/q": negative_pair_distance_squared.mean().item(),
        "formula/d_eff_squared": positive_geometry_squared.item(),
        "formula/D_squared": negative_geometry_squared.item(),
        "formula/V": drift_norm.item(),
        "formula/pps/temperature": raw_pps_temperature.item(),
    }

    return formula_metrics


def calculate_dystress_temperature(similarity: torch.Tensor):
    normalized_similarity = similarity.clamp(-1.0, 1.0)

    temperature_ramp = 0.5 * (
        1.0 + torch.cos((1.0 + normalized_similarity.detach()) * math.pi)
    )

    temperature_range = DYSTRESS_TEMPERATURE_MAXIMUM - DYSTRESS_TEMPERATURE_MINIMUM
    pairwise_temperature = DYSTRESS_TEMPERATURE_MINIMUM + temperature_range * temperature_ramp

    return pairwise_temperature, temperature_ramp


def run_configuration(
    environment: EnvironmentSettings,
    base_hyperparameters: TrainingHyperparameters,
    sweep_configuration: dict,
    device: torch.device,
):
    sweep_training_configuration = {
        name: value
        for name, value in sweep_configuration.items()
        if name != "dataset"
    }
    local_environment = replace(
        environment,
        dataset=sweep_configuration.get("dataset", environment.dataset),
    )
    cosine_defaults = COSINE_SETTINGS[local_environment.dataset]
    hyperparameters = replace(
        base_hyperparameters,
        cosine_temperature_minimum=cosine_defaults[0],
        cosine_temperature_maximum=cosine_defaults[1],
        cosine_period=cosine_defaults[2],
        **sweep_training_configuration,
    )
    validate_hyperparameters(hyperparameters)
    run_name = build_run_name(local_environment, hyperparameters)
    run_directory = local_environment.output_directory / run_name

    if run_is_complete(run_directory, local_environment, hyperparameters):
        print(f"skipping completed {run_name}", flush=True)

        return

    runtime = setup_training(local_environment, hyperparameters, device)
    run_training(runtime)


def run_is_complete(
    run_directory: Path,
    environment: EnvironmentSettings,
    hyperparameters: TrainingHyperparameters,
):
    metrics_path = run_directory / "metrics.jsonl"

    if not metrics_path.exists():
        return False

    final_evaluated_epoch = 0

    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line in metrics_file:
            record = json.loads(line)

            if "quality/knn_accuracy" in record:
                final_evaluated_epoch = max(
                    final_evaluated_epoch,
                    int(record.get("training/epoch", 0)),
                )

    return final_evaluated_epoch >= hyperparameters.epochs


def run_sweep(
    sweep_name: str,
    environment: EnvironmentSettings,
    base_hyperparameters: TrainingHyperparameters,
    device: torch.device,
):
    print(
        f"running sweep {sweep_name} ({len(SWEEPS[sweep_name])} configurations) "
        f"on {environment.dataset}",
        flush=True,
    )
    failures = []

    for sweep_configuration in SWEEPS[sweep_name]:
        print(
            "starting sweep configuration "
            + json.dumps(sweep_configuration, sort_keys=True),
            flush=True,
        )

        try:
            run_configuration(environment, base_hyperparameters, sweep_configuration, device)

        except BaseException as error:
            print(
                "failed sweep configuration "
                + json.dumps(sweep_configuration, sort_keys=True),
                flush=True,
            )
            traceback.print_exception(error)
            failures.append(sweep_configuration)

    if failures:
        failed_configurations = json.dumps(failures, sort_keys=True)
        raise RuntimeError(f"sweep configurations failed: {failed_configurations}")


def main():
    arguments = parse_arguments()

    if arguments.print_sweep is not None:
        print_sweep(arguments.print_sweep)

        return

    environment = set_environment(arguments)
    hyperparameters = set_hyperparameters(arguments, environment)
    device = select_device(arguments.device)

    if arguments.sweep is not None:
        run_sweep(arguments.sweep, environment, hyperparameters, device)

        return

    runtime = setup_training(environment, hyperparameters, device)
    run_training(runtime)


if __name__ == "__main__":
    main()
