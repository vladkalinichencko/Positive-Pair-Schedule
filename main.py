import argparse
import concurrent.futures
import itertools
import json
import math
import multiprocessing
import os
import random
import threading
import traceback
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from clearml import Dataset as ClearMLDataset
from clearml import Task
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset
from tqdm import tqdm
from urllib3.exceptions import InsecureRequestWarning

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
    "imagenet100": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "classes": 100,
        "image_size": 224,
    },
}

ACTIVE_DATASETS = ("cifar10", "cifar100", "imagenet100")
HYPOTHESIS_SWEEP_DATASETS = ("cifar10", "cifar100")
STATIC_SWEEP_DATASETS = ("cifar10",)
STATIC_TEMPERATURES = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)
PPS_ALPHAS = (0.5, 1.0, math.sqrt(2), 2.0)
PPS_HYBRID_ALPHAS = (0.2, *PPS_ALPHAS)

DEFAULT_PARALLEL_EXPERIMENTS = 2
DEFAULT_DATA_WORKERS = 4
LOG_EVERY_STEPS = 10

BASELINE_SCHEDULES = ("static", "cosine_time", "macl", "dystress", "qiu")
PROPOSED_SCHEDULES = ("pps", "pps_hybrid", "propb", "propb_ema", "propb_clip", "propb_mix")
SCHEDULES = BASELINE_SCHEDULES + PROPOSED_SCHEDULES

BF16_DTYPE = torch.bfloat16
BATCH_SIZE = 256
FEATURE_DIMENSION = 128
LEARNING_RATE = 0.05
WEIGHT_DECAY = 0.0005
SGD_MOMENTUM = 0.9
LINEAR_PROBE_EPOCHS = 30

COSINE_TEMPERATURE_MINIMUM = 0.1
COSINE_TEMPERATURE_MAXIMUM = 0.5
COSINE_TEMPERATURE_PERIOD = 200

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

PROPB_MIX_WEIGHT = 0.3
RANDOM_SEED = 0

SWEEPS = {
    "static": [
        {
            "schedule": "static",
            "initial_temperature": temperature,
        }
        for temperature in STATIC_TEMPERATURES
    ],

    "hypotheses": [
        {
            "schedule": "cosine_time",
        },
        {
            "schedule": "macl",
        },
        {
            "schedule": "dystress",
        },
        {
            "schedule": "qiu",
        }
    ]
    + [
        {
            "schedule": "pps",
            "pps_alpha": alpha,
        }
        for alpha in PPS_ALPHAS
    ]
    + [
        {
            "schedule": "pps_hybrid",
            "pps_alpha": alpha,
        }
        for alpha in PPS_ALPHAS
    ]
    + [
        {
            "schedule": "propb",
        },
        {
            "schedule": "propb_clip",
        },
        {
            "schedule": "propb_mix",
        },
    ]
    + [
        {
            "schedule": "propb_ema",
            "propb_ema_beta": beta,
        }
        for beta in (0.95, 0.98, 0.99)
    ],
}

SWEEPS["imagenet_pps"] = [
    {
        "dataset": "imagenet100",
        "schedule": schedule,
        "pps_alpha": alpha,
    }
    for schedule in ("pps", "pps_hybrid")
    for alpha in PPS_ALPHAS
]

SWEEPS["final"] = (
    [
        {
            "dataset": "cifar10",
            **configuration,
        }
        for configuration in SWEEPS["static"]
    ]
    + [
        {
            "dataset": dataset,
            **configuration,
        }
        for dataset in HYPOTHESIS_SWEEP_DATASETS
        for configuration in SWEEPS["hypotheses"]
    ]
)

CORRECTED_FORMULA_CONFIGURATIONS = [
    {
        "dataset": dataset,
        "schedule": schedule,
    }
    for dataset in ACTIVE_DATASETS
    for schedule in ("propb", "propb_clip", "propb_mix")
] + [
    {
        "dataset": dataset,
        "schedule": "pps",
        "pps_alpha": alpha,
    }
    for dataset in ACTIVE_DATASETS
    for alpha in PPS_ALPHAS
] + [
    {
        "dataset": dataset,
        "schedule": "pps_hybrid",
        "pps_alpha": alpha,
    }
    for dataset in ACTIVE_DATASETS
    for alpha in PPS_HYBRID_ALPHAS
]

SWEEPS["corrected_formulas_a"] = CORRECTED_FORMULA_CONFIGURATIONS[::2]
SWEEPS["corrected_formulas_b"] = CORRECTED_FORMULA_CONFIGURATIONS[1::2]


@dataclass(frozen=True)
class EnvironmentSettings:
    dataset: str
    data_directory: Path
    output_directory: Path
    imagenet_streaming: bool
    data_fraction: float
    number_of_workers: int
    clearml_enabled: bool
    clearml_project: str
    clearml_dataset_id: str | None


@dataclass(frozen=True)
class TrainingHyperparameters:
    schedule: str
    epochs: int
    initial_temperature: float
    pps_alpha: float
    propb_ema_beta: float
    steps_per_epoch: int | None
    evaluation_every: int
    evaluation_samples: int


@dataclass(frozen=True)
class DatasetLoaders:
    training: DataLoader
    memory: DataLoader
    validation: DataLoader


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
    progress_position: int = 0


@dataclass(frozen=True)
class CompletedSweepRun:
    run_name: str
    configuration_path: Path
    metrics_path: Path
    checkpoint_path: Path


def describe_schedule(hyperparameters: TrainingHyperparameters):
    schedule = hyperparameters.schedule

    if schedule == "cosine_time":
        schedule_configuration = {
            "temperature_minimum": COSINE_TEMPERATURE_MINIMUM,
            "temperature_maximum": COSINE_TEMPERATURE_MAXIMUM,
            "temperature_period": COSINE_TEMPERATURE_PERIOD,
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

    elif schedule in ("pps", "pps_hybrid"):
        schedule_configuration = {
            "initial_temperature": hyperparameters.initial_temperature,
            "alpha": hyperparameters.pps_alpha,
        }

    elif schedule == "propb_ema":
        schedule_configuration = {
            "initial_temperature": hyperparameters.initial_temperature,
            "beta": hyperparameters.propb_ema_beta,
        }

    elif schedule == "propb_mix":
        schedule_configuration = {
            "initial_temperature": hyperparameters.initial_temperature,
            "propb_weight": PROPB_MIX_WEIGHT,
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
        shared_task_id: str | None = None,
    ):
        self.task = None
        self.run_name = run_name
        self.owns_task = False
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
            "precision": "bf16",
            "batch_size": BATCH_SIZE,
            "architecture": "resnet18",
            "feature_dimension": FEATURE_DIMENSION,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "sgd_momentum": SGD_MOMENTUM,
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

        if environment.clearml_enabled:
            if shared_task_id is not None:
                self.task = Task.get_task(task_id=shared_task_id)

            else:
                self.task = Task.init(
                    project_name=environment.clearml_project,
                    task_name=run_name,
                    reuse_last_task_id=False,
                    auto_connect_frameworks=True,
                )
                self.owns_task = True

            self.task.connect(
                self.configuration,
                name=run_name,
            )

    def log_metrics(self, step: int, metrics: dict[str, float]):
        serializable_metrics = {name: float(value) for name, value in metrics.items()}
        record = {"step": step, **serializable_metrics}

        with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")

        if self.task is None:
            return

        clearml_logger = self.task.get_logger()

        for name, value in serializable_metrics.items():
            if self.owns_task:
                group, series = name.split("/", 1) if "/" in name else ("training", name)
            else:
                group = name
                series = self.run_name

            clearml_logger.report_scalar(group, series, value, step)

    def upload_checkpoint(self, checkpoint_path: Path):
        if self.task is not None:
            self.task.upload_artifact(
                name=f"{self.run_name}/checkpoint",
                artifact_object=str(checkpoint_path),
            )

    def close(self):
        if self.task is None:
            return

        self.task.upload_artifact(
            name=f"{self.run_name}/configuration",
            artifact_object=str(self.configuration_path),
        )
        self.task.upload_artifact(
            name=f"{self.run_name}/metrics-jsonl",
            artifact_object=str(self.metrics_path),
        )

        if self.owns_task:
            self.task.close()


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

        diagnostic_temperature = torch.cat(
            [sample_temperature, sample_temperature],
            dim=0,
        )
        normalized_embeddings = torch.cat(
            [normalized_first, normalized_second],
            dim=0,
        )
        diagnostic_similarity = normalized_embeddings @ normalized_embeddings.T
        diagnostic_self_mask = torch.eye(
            2 * batch_size,
            dtype=torch.bool,
            device=device,
        )
        diagnostic_logits = (
            diagnostic_similarity / diagnostic_temperature
        ).masked_fill(
            diagnostic_self_mask,
            -torch.inf,
        )

        updated_temperature_on_device = updated_temperature.to(device)
        metrics = {
            "schedule/applied_sigma": sample_temperature.mean().sqrt().item(),
            "schedule/applied_temperature": sample_temperature.mean().item(),
            "qiu/temperature_min": updated_temperature_on_device.min().item(),
            "qiu/temperature_mean": updated_temperature_on_device.mean().item(),
            "qiu/temperature_max": updated_temperature_on_device.max().item(),
            "qiu/temperature_gradient_mean": updated_temperature_gradient.mean().item(),
            "qiu/loss_moving_average_mean": self.loss_moving_average[sample_indices].mean().item(),
            "qiu/rho": QIU_RHO,
            "qiu/temperature_learning_rate": QIU_TEMPERATURE_LEARNING_RATE,
            "qiu/temperature_momentum": QIU_TEMPERATURE_MOMENTUM,
            "qiu/loss_momentum": self.loss_momentum,
        }

        return loss, diagnostic_logits, metrics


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
            raw_next_sigma = math.sqrt(formula_metrics["formula/pps/temperature"])

        elif schedule == "pps_hybrid":
            raw_next_sigma = math.sqrt(formula_metrics["formula/pps_hybrid/temperature"])

        elif schedule == "propb":
            raw_next_sigma = math.sqrt(formula_metrics["formula/propb/temperature"])

        elif schedule == "propb_ema":
            previous_sigma = self.sigma
            raw_propb_sigma = math.sqrt(formula_metrics["formula/propb/temperature"])
            beta = self.hyperparameters.propb_ema_beta
            retained_sigma = beta * previous_sigma
            introduced_sigma = (1.0 - beta) * raw_propb_sigma
            raw_next_sigma = retained_sigma + introduced_sigma

        elif schedule == "propb_clip":
            raw_propb_sigma = math.sqrt(formula_metrics["formula/propb/temperature"])
            pps_floor_sigma = math.sqrt(formula_metrics["formula/pps/temperature"])
            raw_next_sigma = max(raw_propb_sigma, pps_floor_sigma)

        elif schedule == "propb_mix":
            raw_propb_sigma = math.sqrt(formula_metrics["formula/propb/temperature"])
            raw_pps_sigma = math.sqrt(formula_metrics["formula/pps/temperature"])
            propb_contribution = PROPB_MIX_WEIGHT * raw_propb_sigma
            pps_contribution = (1.0 - PROPB_MIX_WEIGHT) * raw_pps_sigma
            raw_next_sigma = propb_contribution + pps_contribution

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


class HuggingFaceStreamingTwoViews(IterableDataset):
    def __init__(self, source, transform):
        self.source = source
        self.transform = transform

    def __iter__(self):
        for sample_index, item in enumerate(self.source):
            image = item["image"].convert("RGB")
            label = int(item["label"])
            first_view = self.transform(image)
            second_view = self.transform(image)

            yield first_view, second_view, label, sample_index


class HuggingFaceStreamingSingleView(IterableDataset):
    def __init__(self, source, transform):
        self.source = source
        self.transform = transform

    def __iter__(self):
        for item in self.source:
            image = item["image"].convert("RGB")
            label = int(item["label"])
            transformed_image = self.transform(image)
            yield (transformed_image, label)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-sweep", choices=SWEEPS)
    parser.add_argument("--run-sweep", "--run_sweep", choices=SWEEPS)
    parser.add_argument(
        "--parallel-experiments",
        "--parallel_experiments",
        type=int,
        default=DEFAULT_PARALLEL_EXPERIMENTS,
    )
    parser.add_argument("--probe-dataset", action="store_true")
    parser.add_argument("--dataset", choices=ACTIVE_DATASETS, default="cifar100")
    parser.add_argument("--data-directory", "--data_directory", type=Path, default=Path("data"))
    parser.add_argument("--output-directory", "--output_directory", type=Path, default=Path("results"))
    parser.add_argument("--imagenet-streaming", "--imagenet_streaming", type=parse_boolean, default=True)
    parser.add_argument("--data-fraction", "--data_fraction", type=float, default=1.0)
    parser.add_argument("--number-of-workers", "--number_of_workers", type=int, default=DEFAULT_DATA_WORKERS)
    parser.add_argument("--clearml-enabled", "--clearml_enabled", type=parse_boolean, default=True)
    parser.add_argument("--clearml-project", "--clearml_project", default="lukmanov-team/Bandwidth Scheduling")
    parser.add_argument("--clearml-dataset-id", "--clearml_dataset_id")
    parser.add_argument("--schedule", choices=SCHEDULES, default="pps")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--initial-temperature", "--initial_temperature", type=float, default=0.5)
    parser.add_argument("--pps-alpha", "--pps_alpha", type=float, default=math.sqrt(2))
    parser.add_argument("--propb-ema-beta", "--propb_ema_beta", type=float, default=0.95)
    parser.add_argument("--steps-per-epoch", "--steps_per_epoch", type=int)
    parser.add_argument("--evaluation-every", "--evaluation_every", type=int, default=10)
    parser.add_argument("--evaluation-samples", "--evaluation_samples", type=int, default=5000)
    arguments = parser.parse_args()

    return arguments


def parse_boolean(value):
    if isinstance(value, bool):
        return value

    normalized_value = value.lower()

    if normalized_value in {"1", "true", "yes", "on"}:
        return True

    if normalized_value in {"0", "false", "no", "off"}:
        return False

    raise argparse.ArgumentTypeError(value)


def configure_runtime_environment():
    if "HF_TOKEN" not in os.environ and "HUGGING_FACE_HUB_TOKEN" in os.environ:
        os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]

    warnings.filterwarnings(
        "ignore",
        category=InsecureRequestWarning,
        message="Unverified HTTPS request is being made to host 'api.blackhole2.ai.innopolis.university'.*",
    )


def set_environment(arguments):
    environment = EnvironmentSettings(
        dataset=arguments.dataset,
        data_directory=arguments.data_directory,
        output_directory=arguments.output_directory,
        imagenet_streaming=arguments.imagenet_streaming,
        data_fraction=arguments.data_fraction,
        number_of_workers=arguments.number_of_workers,
        clearml_enabled=arguments.clearml_enabled,
        clearml_project=arguments.clearml_project,
        clearml_dataset_id=arguments.clearml_dataset_id or None,
    )
    validate_environment(environment)

    return environment


def set_hyperparameters(arguments):
    hyperparameters = TrainingHyperparameters(
        schedule=arguments.schedule,
        epochs=arguments.epochs,
        initial_temperature=arguments.initial_temperature,
        pps_alpha=arguments.pps_alpha,
        propb_ema_beta=arguments.propb_ema_beta,
        steps_per_epoch=arguments.steps_per_epoch,
        evaluation_every=arguments.evaluation_every,
        evaluation_samples=arguments.evaluation_samples,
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


def validate_hyperparameters(hyperparameters: TrainingHyperparameters):
    if hyperparameters.schedule not in SCHEDULES:
        raise ValueError(hyperparameters.schedule)
    positive_values = (
        hyperparameters.epochs,
        hyperparameters.initial_temperature,
        hyperparameters.pps_alpha,
        hyperparameters.evaluation_every,
        hyperparameters.evaluation_samples,
    )

    if min(positive_values) <= 0:
        raise ValueError("training hyperparameters must be positive")

    if not 0 <= hyperparameters.propb_ema_beta < 1:
        raise ValueError("propb_ema_beta must be in [0, 1)")


def print_sweep(sweep_name: str):
    if sweep_name == "final":
        print("./launch_clearml.sh run_sweep=final")

        return

    if sweep_name == "imagenet_pps":
        print("./launch_clearml.sh dataset=imagenet100 run_sweep=imagenet_pps imagenet_streaming=false")

        return

    if sweep_name in ("corrected_formulas_a", "corrected_formulas_b"):
        print(
            f"./launch_clearml.sh run_sweep={sweep_name} "
            "parallel_experiments=1 imagenet_streaming=false"
        )

        return

    sweep_datasets = STATIC_SWEEP_DATASETS if sweep_name == "static" else HYPOTHESIS_SWEEP_DATASETS

    for dataset in sweep_datasets:
        formatted_arguments = [
            f"dataset={dataset}",
            f"run_sweep={sweep_name}",
        ]

        if dataset == "imagenet100":
            formatted_arguments.append("imagenet_streaming=false")

        print("./launch_clearml.sh " + " ".join(formatted_arguments))


def build_run_name(environment: EnvironmentSettings, hyperparameters: TrainingHyperparameters):
    stream_suffix = "_stream" if environment.dataset == "imagenet100" and environment.imagenet_streaming else ""

    schedule = hyperparameters.schedule

    if schedule == "cosine_time":
        schedule_suffix = (
            f"tau{COSINE_TEMPERATURE_MINIMUM:.3g}-{COSINE_TEMPERATURE_MAXIMUM:.3g}"
            f"_period{COSINE_TEMPERATURE_PERIOD}"
        )

    elif schedule == "macl":
        schedule_suffix = (
            f"tau{MACL_BASE_TEMPERATURE:.3g}"
            f"_alpha{MACL_ALIGNMENT_SCALE:.3g}"
            f"_A0{MACL_INITIAL_ALIGNMENT:.3g}"
        )

    elif schedule == "dystress":
        schedule_suffix = (
            f"tau{DYSTRESS_TEMPERATURE_MINIMUM:.3g}"
            f"-{DYSTRESS_TEMPERATURE_MAXIMUM:.3g}"
        )

    elif schedule == "qiu":
        schedule_suffix = (
            f"tau{QIU_INITIAL_TEMPERATURE:.3g}"
            f"_range{QIU_TEMPERATURE_MINIMUM:.3g}-{QIU_TEMPERATURE_MAXIMUM:.3g}"
            f"_rho{QIU_RHO:.3g}"
        )

    elif schedule in ("pps", "pps_hybrid"):
        schedule_suffix = (
            f"tau{hyperparameters.initial_temperature:.3g}"
            f"_alpha{hyperparameters.pps_alpha:.3g}"
        )

    elif schedule == "propb_ema":
        schedule_suffix = (
            f"tau{hyperparameters.initial_temperature:.3g}"
            f"_beta{hyperparameters.propb_ema_beta:.3g}"
        )

    else:
        schedule_suffix = f"tau{hyperparameters.initial_temperature:.3g}"

    epoch_suffix = "" if hyperparameters.epochs == 100 else f"_e{hyperparameters.epochs}"
    run_name = f"{environment.dataset}{stream_suffix}_{schedule}_{schedule_suffix}{epoch_suffix}_bf16"

    return run_name


def setup_training(
    environment: EnvironmentSettings,
    hyperparameters: TrainingHyperparameters,
    shared_task_id: str | None = None,
    progress_position: int = 0,
):
    device = set_cuda_device()
    set_reproducibility()
    dataset_loaders = set_datasets(environment, hyperparameters)
    training_tools = set_model(
        hyperparameters,
        environment,
        dataset_loaders,
        device,
    )
    bandwidth_scheduler = BandwidthScheduler(hyperparameters)
    run_name = build_run_name(environment, hyperparameters)
    experiment_logger = ExperimentLogger(
        environment,
        hyperparameters,
        run_name,
        shared_task_id=shared_task_id,
    )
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
        progress_position=progress_position,
    )

    return runtime


def set_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an NVIDIA CUDA GPU")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected NVIDIA GPU does not support BF16")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    return device


def set_reproducibility():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)


def set_datasets(environment: EnvironmentSettings, hyperparameters: TrainingHyperparameters):
    training_loader = make_training_loader(environment)

    memory_loader, validation_loader = make_evaluation_loaders(
        environment,
        hyperparameters.evaluation_samples,
    )

    dataset_loaders = DatasetLoaders(
        training=training_loader,
        memory=memory_loader,
        validation=validation_loader,
    )

    return dataset_loaders


def set_model(
    hyperparameters: TrainingHyperparameters,
    environment: EnvironmentSettings,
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
        training_dataset = dataset_loaders.training.dataset

        if isinstance(training_dataset, IterableDataset):
            raise ValueError(
                "Qiu iSogCLR requires stable sample indices; use --imagenet-streaming false"
            )

        individualized_temperature_loss = IndividualizedTemperatureLoss(
            sample_count=len(training_dataset),
        )

    training_tools = TrainingTools(
        model=model,
        optimizer=optimizer,
        learning_rate_scheduler=learning_rate_scheduler,
        individualized_temperature_loss=individualized_temperature_loss,
    )

    return training_tools


def make_training_loader(environment: EnvironmentSettings):
    training_transform, _ = make_transforms(environment.dataset)
    raw_training_dataset = load_training_dataset(environment)

    if isinstance(raw_training_dataset, IterableDataset):
        training_loader = DataLoader(
            raw_training_dataset,
            batch_size=BATCH_SIZE,
            num_workers=environment.number_of_workers,
            drop_last=True,
            persistent_workers=environment.number_of_workers > 0,
        )

        return training_loader

    selected_training_dataset = select_fraction(raw_training_dataset, environment.data_fraction)
    two_view_dataset = TwoViews(selected_training_dataset, training_transform)

    training_loader = DataLoader(
        two_view_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=environment.number_of_workers,
        persistent_workers=environment.number_of_workers > 0,
    )

    return training_loader


def load_training_dataset(environment: EnvironmentSettings):
    training_transform, _ = make_transforms(environment.dataset)

    if environment.clearml_dataset_id is not None:
        training_root, _ = resolve_clearml_image_folders(environment.clearml_dataset_id)
        raw_training_dataset = torchvision.datasets.ImageFolder(training_root)

        return raw_training_dataset

    if environment.dataset in ("cifar10", "cifar100"):
        raw_training_dataset = load_torchvision_dataset(
            environment.dataset,
            environment.data_directory,
            train=True,
        )

        return raw_training_dataset

    hugging_face_dataset = load_imagenet_split(environment, "train")

    if environment.imagenet_streaming:
        shuffled_dataset = hugging_face_dataset.shuffle(seed=RANDOM_SEED, buffer_size=10000)
        streaming_dataset = HuggingFaceStreamingTwoViews(shuffled_dataset, training_transform)

        return streaming_dataset

    mapped_dataset = HuggingFaceMapDataset(hugging_face_dataset)

    return mapped_dataset


def make_evaluation_loaders(environment: EnvironmentSettings, evaluation_samples: int):
    _, evaluation_transform = make_transforms(environment.dataset)

    memory_dataset, validation_dataset = load_evaluation_datasets(
        environment,
        evaluation_samples,
        evaluation_transform,
    )

    if isinstance(memory_dataset, IterableDataset):
        memory_loader = DataLoader(memory_dataset, batch_size=BATCH_SIZE, num_workers=0)
        validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, num_workers=0)

        return memory_loader, validation_loader

    selected_memory_dataset = select_random_subset(memory_dataset, evaluation_samples, seed=101)
    selected_validation_dataset = select_random_subset(validation_dataset, evaluation_samples, seed=202)

    memory_loader = DataLoader(SingleView(selected_memory_dataset, evaluation_transform), batch_size=BATCH_SIZE)
    validation_loader = DataLoader(SingleView(selected_validation_dataset, evaluation_transform), batch_size=BATCH_SIZE)

    return memory_loader, validation_loader


def load_evaluation_datasets(environment: EnvironmentSettings, evaluation_samples: int, evaluation_transform):
    if environment.clearml_dataset_id is not None:
        training_root, validation_root = resolve_clearml_image_folders(environment.clearml_dataset_id)
        memory_dataset = torchvision.datasets.ImageFolder(training_root)
        validation_dataset = torchvision.datasets.ImageFolder(validation_root)

        return memory_dataset, validation_dataset

    if environment.dataset in ("cifar10", "cifar100"):
        memory_dataset = load_torchvision_dataset(
            environment.dataset,
            environment.data_directory,
            train=True,
        )

        validation_dataset = load_torchvision_dataset(
            environment.dataset,
            environment.data_directory,
            train=False,
        )

        return memory_dataset, validation_dataset

    if not environment.imagenet_streaming:
        memory_source = load_imagenet_split(environment, "train")
        validation_source = load_imagenet_split(environment, "validation")

        memory_dataset = HuggingFaceMapDataset(memory_source)
        validation_dataset = HuggingFaceMapDataset(validation_source)

        return memory_dataset, validation_dataset

    memory_source = load_imagenet_split(environment, "train").take(evaluation_samples)
    validation_source = load_imagenet_split(environment, "validation").take(evaluation_samples)

    memory_dataset = HuggingFaceStreamingSingleView(memory_source, evaluation_transform)
    validation_dataset = HuggingFaceStreamingSingleView(validation_source, evaluation_transform)

    return memory_dataset, validation_dataset


def load_imagenet_split(environment: EnvironmentSettings, split: str):
    cache_directory = environment.data_directory / "imagenet100"

    imagenet_split = load_dataset(
        "clane9/imagenet-100",
        split=split,
        streaming=environment.imagenet_streaming,
        cache_dir=str(cache_directory),
    )

    return imagenet_split


def resolve_clearml_image_folders(clearml_dataset_id: str):
    clearml_dataset = ClearMLDataset.get(dataset_id=clearml_dataset_id)
    dataset_root = Path(clearml_dataset.get_local_copy())
    training_root = dataset_root / "train"
    validation_root = dataset_root / "val"

    if not validation_root.exists():
        validation_root = dataset_root / "validation"

    return training_root, validation_root


def load_torchvision_dataset(dataset_name: str, data_directory: Path, train: bool):
    if dataset_name == "cifar10":
        dataset_class = torchvision.datasets.CIFAR10

    elif dataset_name == "cifar100":
        dataset_class = torchvision.datasets.CIFAR100

    else:
        raise ValueError(dataset_name)

    archive_path = data_directory / dataset_class.filename
    extracted_path = data_directory / dataset_class.base_folder
    archive_size = archive_path.stat().st_size if archive_path.exists() else 0
    print(
        f"opening {dataset_name} {'train' if train else 'test'}: "
        f"extracted_cache={extracted_path.exists()} "
        f"archive={archive_size / (1024**2):.1f} MiB",
        flush=True,
    )
    stop_monitor = threading.Event()

    def report_download_progress():
        elapsed_seconds = 0
        previous_size = archive_size

        while not stop_monitor.wait(10):
            elapsed_seconds += 10
            current_size = archive_path.stat().st_size if archive_path.exists() else 0
            size_change = current_size - previous_size
            print(
                f"loading {dataset_name}: {elapsed_seconds}s, "
                f"archive={current_size / (1024**2):.1f} MiB, "
                f"change={size_change / (1024**2):+.1f} MiB",
                flush=True,
            )
            previous_size = current_size

    monitor = threading.Thread(target=report_download_progress, daemon=True)
    monitor.start()

    try:
        dataset = dataset_class(root=data_directory, train=train, download=True)

    finally:
        stop_monitor.set()
        monitor.join()

    print(
        f"loaded {dataset_name} {'train' if train else 'test'} ({len(dataset)} samples)",
        flush=True,
    )

    return dataset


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


def select_fraction(dataset: Dataset, fraction: float):
    if fraction >= 1:
        return dataset

    selected_count = max(1, int(len(dataset) * fraction))
    selected_dataset = select_random_subset(dataset, selected_count, seed=RANDOM_SEED)

    return selected_dataset


def select_random_subset(dataset: Dataset, count: int, seed: int):
    if count <= 0 or len(dataset) <= count:
        return dataset

    generator = torch.Generator().manual_seed(seed)
    selected_indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    selected_dataset = Subset(dataset, selected_indices)

    return selected_dataset


def run_training(runtime: TrainingRuntime):
    for epoch in range(runtime.hyperparameters.epochs):
        print_epoch_status(runtime, epoch, "starting")
        train_epoch(runtime, epoch)
        advance_learning_rate(runtime)

        completed_epoch = epoch + 1
        should_run_evaluation = (
            completed_epoch % runtime.hyperparameters.evaluation_every == 0
            or completed_epoch == runtime.hyperparameters.epochs
        )

        if should_run_evaluation:
            evaluate(runtime, epoch)

        checkpoint_path = save_checkpoint(runtime, epoch)

        if should_run_evaluation:
            upload_checkpoint(runtime, checkpoint_path)

        print_epoch_status(runtime, epoch, "completed")

    runtime.experiment_logger.close()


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

    epoch_batches = form_epoch_batches(runtime)
    progress = tqdm(
        epoch_batches,
        desc=f"{runtime.experiment_logger.run_name} epoch {epoch + 1}/{runtime.hyperparameters.epochs}",
        position=runtime.progress_position,
        leave=False,
    )

    for batch in progress:
        step_result = train_step(runtime, batch, epoch)

        if runtime.global_step % LOG_EVERY_STEPS == 0:
            log_training_step(runtime, step_result, epoch)

        progress.set_postfix(
            loss=f"{step_result['loss']:.3f}",
            sigma=f"{step_result['schedule_metrics']['schedule/applied_sigma']:.3f}",
        )

        runtime.global_step += 1


def form_epoch_batches(runtime: TrainingRuntime):
    training_loader = runtime.loaders.training
    steps_per_epoch = runtime.hyperparameters.steps_per_epoch

    if steps_per_epoch is None:
        return training_loader

    epoch_batches = itertools.islice(training_loader, steps_per_epoch)

    return epoch_batches


def train_step(runtime: TrainingRuntime, batch, epoch: int):
    first_view, second_view, _, sample_indices = batch
    first_view = first_view.to(runtime.device, non_blocking=True)
    second_view = second_view.to(runtime.device, non_blocking=True)
    runtime.tools.optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=BF16_DTYPE):
        _, first_embeddings = runtime.tools.model(first_view)
        _, second_embeddings = runtime.tools.model(second_view)
        loss, _, schedule_metrics = resolve_loss(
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
    quality_metrics = calculate_representation_quality(first_embeddings, second_embeddings)

    step_result = {
        "loss": loss.item(),
        "schedule_metrics": schedule_metrics,
        "formula_metrics": formula_metrics,
        "quality_metrics": quality_metrics,
    }

    return step_result


def log_training_step(runtime: TrainingRuntime, step_result: dict, epoch: int):
    epoch_number = epoch + 1
    schedule = runtime.hyperparameters.schedule
    formula_metrics = {
        name: value
        for name, value in step_result["formula_metrics"].items()
        if name in {
            "formula/p",
            "formula/q",
            "formula/d_eff_squared",
            "formula/D_squared",
            "formula/V",
        }
    }

    if schedule == "pps":
        formula_metrics["formula/pps/temperature"] = step_result["formula_metrics"]["formula/pps/temperature"]

    elif schedule == "pps_hybrid":
        formula_metrics.update(
            {
                name: value
                for name, value in step_result["formula_metrics"].items()
                if name.startswith("formula/pps_hybrid/")
            }
        )

    elif schedule in ("propb", "propb_clip", "propb_mix"):
        formula_metrics.update(
            {
                name: value
                for name, value in step_result["formula_metrics"].items()
                if name.startswith("formula/propb/")
            }
        )

        if schedule in ("propb_clip", "propb_mix"):
            formula_metrics["formula/pps/temperature"] = step_result["formula_metrics"]["formula/pps/temperature"]

    training_metrics = {
        "training/loss": step_result["loss"],
        "training/epoch": epoch_number,
        **formula_metrics,
        **step_result["quality_metrics"],
    }
    runtime.experiment_logger.log_metrics(runtime.global_step, training_metrics)


def advance_learning_rate(runtime: TrainingRuntime):
    runtime.tools.learning_rate_scheduler.step()


def evaluate(runtime: TrainingRuntime, epoch: int):
    memory_features, memory_labels = collect_features(
        runtime.tools.model,
        runtime.loaders.memory,
        runtime.device,
        runtime.hyperparameters.evaluation_samples,
    )
    validation_features, validation_labels = collect_features(
        runtime.tools.model,
        runtime.loaders.validation,
        runtime.device,
        runtime.hyperparameters.evaluation_samples,
    )
    class_count = DATASET_SPECS[runtime.environment.dataset]["classes"]

    knn_accuracy_value = calculate_knn_accuracy(
        memory_features,
        memory_labels,
        validation_features,
        validation_labels,
        class_count,
    )
    linear_probe_accuracy_value = calculate_linear_probe_accuracy(
        memory_features,
        memory_labels,
        validation_features,
        validation_labels,
        class_count,
        runtime.device,
    )

    evaluation_metrics = {
        "quality/knn_accuracy": knn_accuracy_value,
        "quality/linear_probe_accuracy": linear_probe_accuracy_value,
        "training/epoch": epoch + 1,
    }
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


def upload_checkpoint(runtime: TrainingRuntime, checkpoint_path: Path):
    runtime.experiment_logger.upload_checkpoint(checkpoint_path)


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

    if schedule in PROPOSED_SCHEDULES or schedule == "static":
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

        return loss, logits, schedule_metrics

    if schedule == "cosine_time":
        cosine_phase = math.pi * (epoch + 1) / COSINE_TEMPERATURE_PERIOD
        cosine_factor = 0.5 * (1.0 + math.cos(cosine_phase))
        temperature_range = COSINE_TEMPERATURE_MAXIMUM - COSINE_TEMPERATURE_MINIMUM
        temperature = COSINE_TEMPERATURE_MINIMUM + temperature_range * cosine_factor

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
            "cosine/temperature_minimum": COSINE_TEMPERATURE_MINIMUM,
            "cosine/temperature_maximum": COSINE_TEMPERATURE_MAXIMUM,
            "cosine/temperature_period": COSINE_TEMPERATURE_PERIOD,
        }

        return loss, logits, schedule_metrics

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
            "macl/base_temperature": MACL_BASE_TEMPERATURE,
            "macl/alignment_scale": MACL_ALIGNMENT_SCALE,
            "macl/initial_alignment": MACL_INITIAL_ALIGNMENT,
            "macl/alignment_difference": alignment_difference,
            "macl/temperature_multiplier": temperature_multiplier,
            "macl/positive_probability_mean": positive_probability.mean().item(),
            "macl/gradient_reweighting_mean": gradient_reweighting.mean().item(),
            "macl/gradient_reweighting_max": gradient_reweighting.max().item(),
        }

        return loss, logits, schedule_metrics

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
            "dystress/temperature_mean": mean_temperature.item(),
            "dystress/temperature_max": pairwise_temperature.max().item(),
            "dystress/configured_temperature_minimum": DYSTRESS_TEMPERATURE_MINIMUM,
            "dystress/configured_temperature_maximum": DYSTRESS_TEMPERATURE_MAXIMUM,
        }

        return loss, logits, schedule_metrics

    if schedule == "qiu":
        if individualized_temperature_loss is None:
            raise RuntimeError("Qiu iSogCLR loss is not initialized")

        loss, logits, schedule_metrics = individualized_temperature_loss(
            first_embeddings,
            second_embeddings,
            sample_indices,
        )

        return loss, logits, schedule_metrics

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
    normalized_embeddings = F.normalize(torch.cat([first_embeddings, second_embeddings]).float(), dim=1)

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


def _lambert_w(x: float) -> float:
    """Principal branch W(x) for x >= 0 via Newton's method (no scipy dependency).
    Initialised at log(1+x), which keeps Newton convergent for both small and
    large x (a constant init diverges once x is large)."""
    if x <= 0.0:
        return 0.0
    w = math.log1p(x)
    for _ in range(60):
        exp_w = math.exp(w)
        w -= (w * exp_w - x) / (exp_w * (w + 1.0))
    return w


def proposition_b_constant(num_negatives: float) -> float:
    """Denominator of the Proposition B gradient-norm optimum: 2*(1 + W(N/e)).

    The legacy 2.557 is the SINGLE-negative-cluster case 2*(1 + W(1/e)). With N
    separate negatives the softmax stationarity condition is a*u = 1 + N*exp(-a*u),
    i.e. a*u = 1 + W(N/e), so the constant grows with the batch negative count
    (N=255 -> 8.67, N=511 -> 9.76). Using 2.557 for a real batch makes Proposition B
    request a too-large bandwidth.
    """
    return 2.0 * (1.0 + _lambert_w(max(num_negatives, 1.0) / math.e))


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

    uniform_pair_weights = torch.ones_like(gaussian_weights)
    sigma_free_positive_weights = normalize_masked_weights(
        uniform_pair_weights,
        geometry["positive_mask"],
    )
    sigma_free_negative_weights = normalize_masked_weights(
        uniform_pair_weights,
        geometry["negative_mask"],
    )

    sigma_free_positive_centroids = (
        sigma_free_positive_weights @ geometry["normalized_embeddings"]
    )
    sigma_free_negative_centroids = (
        sigma_free_negative_weights @ geometry["normalized_embeddings"]
    )

    positive_geometry_vectors = positive_centroids - geometry["normalized_embeddings"]
    negative_geometry_vectors = geometry["normalized_embeddings"] - negative_centroids
    drift_vectors = positive_centroids - negative_centroids
    sigma_free_centroid_gap_vectors = (
        sigma_free_positive_centroids - sigma_free_negative_centroids
    )

    positive_geometry_norm_each = positive_geometry_vectors.norm(dim=1)
    negative_geometry_norm_each = negative_geometry_vectors.norm(dim=1)
    drift_norm_each = drift_vectors.norm(dim=1)

    positive_geometry_squared_each = positive_geometry_norm_each.square()
    negative_geometry_squared_each = negative_geometry_norm_each.square()

    drift_norm = drift_norm_each.mean()
    sigma_free_centroid_gap = sigma_free_centroid_gap_vectors.norm(dim=1).mean()

    positive_geometry_squared = positive_geometry_squared_each.mean()
    negative_geometry_squared = negative_geometry_squared_each.mean()

    positive_pair_distance_squared = geometry["distance_squared"][
        geometry["row_indices"],
        geometry["positive_indices"],
    ]
    negative_pair_distance_squared = geometry["distance_squared"][geometry["negative_mask"]]
    cluster_size_squared_each = positive_pair_distance_squared / 4.0
    cluster_size_squared_mean = cluster_size_squared_each.mean()

    num_negatives_per_anchor = geometry["negative_mask"].sum(dim=1).float().mean().item()
    propb_constant = proposition_b_constant(num_negatives_per_anchor)

    geometry_squared_difference_each = negative_geometry_squared_each - positive_geometry_squared_each
    geometry_squared_difference_divided_each = geometry_squared_difference_each / propb_constant

    propb_temperature_before_clamp_each = geometry_squared_difference_divided_each - cluster_size_squared_each
    propb_temperature_clamped_each = propb_temperature_before_clamp_each.clamp_min(0.0)

    geometry_squared_difference_divided = geometry_squared_difference_divided_each.mean()

    propb_temperature_clamped = propb_temperature_clamped_each.mean()

    raw_pps_sigma = pps_alpha * positive_geometry_squared.sqrt()
    raw_pps_temperature = raw_pps_sigma.square()

    proposition_b_scale_factor = 2.0 / propb_constant
    pps_hybrid_interaction = positive_geometry_squared.sqrt() * sigma_free_centroid_gap
    pps_hybrid_gap_squared_half = 0.5 * sigma_free_centroid_gap.square()
    pps_hybrid_geometric_scale_squared = pps_hybrid_interaction + pps_hybrid_gap_squared_half
    pps_hybrid_scale_squared = proposition_b_scale_factor * pps_hybrid_geometric_scale_squared
    raw_pps_hybrid_sigma = pps_alpha * pps_hybrid_scale_squared.sqrt()
    raw_pps_hybrid_temperature = raw_pps_hybrid_sigma.square()

    formula_metrics = {
        "formula/p": positive_pair_distance_squared.mean().item(),
        "formula/q": negative_pair_distance_squared.mean().item(),
        "formula/d_eff_squared": positive_geometry_squared.item(),
        "formula/D_squared": negative_geometry_squared.item(),
        "formula/V": drift_norm.item(),

        "formula/pps/temperature": raw_pps_temperature.item(),

        "formula/pps_hybrid/delta": sigma_free_centroid_gap.item(),
        "formula/pps_hybrid/d_eff_times_delta": pps_hybrid_interaction.item(),
        "formula/pps_hybrid/delta_squared_over_2": pps_hybrid_gap_squared_half.item(),
        "formula/pps_hybrid/temperature": raw_pps_hybrid_temperature.item(),

        "formula/propb/D_squared_minus_d_squared_over_c_N": geometry_squared_difference_divided.item(),
        "formula/propb/d_cluster_squared": cluster_size_squared_mean.item(),
        "formula/propb/temperature": propb_temperature_clamped.item(),
    }

    return formula_metrics


def normalize_masked_weights(weights: torch.Tensor, mask: torch.Tensor):
    masked_weights = weights.masked_fill(~mask, 0.0)
    normalizing_sum = masked_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    normalized_weights = masked_weights / normalizing_sum

    return normalized_weights


def calculate_dystress_temperature(similarity: torch.Tensor):
    normalized_similarity = similarity.clamp(-1.0, 1.0)

    temperature_ramp = 0.5 * (
        1.0 + torch.cos((1.0 + normalized_similarity.detach()) * math.pi)
    )

    temperature_range = DYSTRESS_TEMPERATURE_MAXIMUM - DYSTRESS_TEMPERATURE_MINIMUM
    pairwise_temperature = DYSTRESS_TEMPERATURE_MINIMUM + temperature_range * temperature_ramp

    return pairwise_temperature, temperature_ramp


def calculate_representation_quality(first_embeddings: torch.Tensor, second_embeddings: torch.Tensor):
    combined_embeddings = torch.cat([first_embeddings, second_embeddings])
    embedding_effective_rank = effective_rank(combined_embeddings)

    quality_metrics = {
        "quality/effective_rank": embedding_effective_rank,
    }

    return quality_metrics


@torch.no_grad()
def effective_rank(embeddings: torch.Tensor):
    normalized_embeddings = F.normalize(embeddings.float(), dim=1)
    centered_embeddings = normalized_embeddings - normalized_embeddings.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered_embeddings)
    singular_value_probabilities = singular_values / singular_values.sum().clamp_min(1e-12)
    entropy = -(singular_value_probabilities * singular_value_probabilities.clamp_min(1e-12).log()).sum()
    rank = entropy.exp()

    return rank.item()


@torch.no_grad()
def collect_features(model: nn.Module, loader: DataLoader, device: torch.device, sample_limit: int):
    model.eval()
    collected_features = []
    collected_labels = []
    collected_count = 0

    for images, labels in loader:
        representations, _ = model(images.to(device))
        normalized_features = F.normalize(representations.float(), dim=1).cpu()
        collected_features.append(normalized_features)
        collected_labels.append(labels.cpu())
        collected_count += len(labels)

        if collected_count >= sample_limit:
            break

    features = torch.cat(collected_features)[:sample_limit]
    labels = torch.cat(collected_labels)[:sample_limit]

    return features, labels


@torch.no_grad()
def calculate_knn_accuracy(
    memory_features: torch.Tensor,
    memory_labels: torch.Tensor,
    validation_features: torch.Tensor,
    validation_labels: torch.Tensor,
    class_count: int,
    neighbor_count: int = 20,
):
    neighbor_count = min(neighbor_count, len(memory_features))
    correct_predictions = 0

    for start_index in range(0, len(validation_features), 512):
        query_features = validation_features[start_index : start_index + 512]
        neighbor_indices = (query_features @ memory_features.T).topk(neighbor_count, dim=1).indices
        class_votes = F.one_hot(memory_labels[neighbor_indices], num_classes=class_count).sum(dim=1)
        predictions = class_votes.argmax(dim=1)
        expected_labels = validation_labels[start_index : start_index + 512]
        correct_predictions += (predictions == expected_labels).sum().item()

    accuracy = 100.0 * correct_predictions / max(1, len(validation_labels))

    return accuracy


def calculate_linear_probe_accuracy(
    memory_features: torch.Tensor,
    memory_labels: torch.Tensor,
    validation_features: torch.Tensor,
    validation_labels: torch.Tensor,
    class_count: int,
    device: torch.device,
):
    classifier = nn.Linear(memory_features.shape[1], class_count).to(device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1, momentum=0.9)
    training_features = memory_features.to(device)
    training_labels = memory_labels.to(device)
    validation_features = validation_features.to(device)
    validation_labels = validation_labels.to(device)

    for _ in range(LINEAR_PROBE_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        logits = classifier(training_features)
        loss = F.cross_entropy(logits, training_labels)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        predictions = classifier(validation_features).argmax(dim=1)
        accuracy = 100.0 * (predictions == validation_labels).float().mean().item()

    return accuracy


def probe_dataset(environment: EnvironmentSettings):
    probe_environment = EnvironmentSettings(
        dataset=environment.dataset,
        data_directory=environment.data_directory,
        output_directory=environment.output_directory,
        imagenet_streaming=environment.imagenet_streaming,
        data_fraction=1.0,
        number_of_workers=0,
        clearml_enabled=False,
        clearml_project=environment.clearml_project,
        clearml_dataset_id=environment.clearml_dataset_id,
    )
    training_loader = make_training_loader(probe_environment)
    first_view, second_view, labels, sample_indices = next(iter(training_loader))
    print(
        environment.dataset,
        tuple(first_view.shape),
        tuple(second_view.shape),
        tuple(labels.shape),
        tuple(sample_indices.shape),
    )


def run_sweep_configuration(
    environment: EnvironmentSettings,
    base_hyperparameters: TrainingHyperparameters,
    sweep_configuration: dict,
    worker_position: int,
    shared_task_id: str | None,
):
    try:
        print(
            "starting sweep configuration "
            + json.dumps(sweep_configuration, sort_keys=True),
            flush=True,
        )
        sweep_training_configuration = {
            name: value
            for name, value in sweep_configuration.items()
            if name != "dataset"
        }
        sweep_dataset = sweep_configuration.get("dataset", environment.dataset)
        local_environment = replace(
            environment,
            dataset=sweep_dataset,
            clearml_enabled=environment.clearml_enabled,
        )
        hyperparameters = replace(
            base_hyperparameters,
            **sweep_training_configuration,
        )
        runtime = setup_training(
            local_environment,
            hyperparameters,
            shared_task_id=shared_task_id,
            progress_position=worker_position,
        )
        print(f"starting training {runtime.experiment_logger.run_name}", flush=True)
        run_training(runtime)

        completed_run = CompletedSweepRun(
            run_name=runtime.experiment_logger.run_name,
            configuration_path=runtime.experiment_logger.configuration_path,
            metrics_path=runtime.experiment_logger.metrics_path,
            checkpoint_path=runtime.experiment_logger.run_directory / "checkpoint.pt",
        )

        return completed_run

    except BaseException:
        print(
            "failed sweep configuration "
            + json.dumps(sweep_configuration, sort_keys=True),
            flush=True,
        )
        traceback.print_exc()
        raise


def upload_completed_sweep_run(
    shared_task: Task,
    completed_run: CompletedSweepRun,
):
    shared_task.upload_artifact(
        name=f"{completed_run.run_name}/configuration",
        artifact_object=str(completed_run.configuration_path),
    )
    shared_task.upload_artifact(
        name=f"{completed_run.run_name}/metrics-jsonl",
        artifact_object=str(completed_run.metrics_path),
    )
    shared_task.upload_artifact(
        name=f"{completed_run.run_name}/checkpoint",
        artifact_object=str(completed_run.checkpoint_path),
    )


def run_sweep(
    sweep_name: str,
    environment: EnvironmentSettings,
    base_hyperparameters: TrainingHyperparameters,
    parallel_experiments: int,
):
    if parallel_experiments <= 0:
        raise ValueError("parallel_experiments must be positive")

    print(
        f"preparing datasets for {sweep_name} "
        f"({len(SWEEPS[sweep_name])} configurations)",
        flush=True,
    )
    prepare_sweep_datasets(sweep_name, environment)
    print(f"datasets ready for {sweep_name}", flush=True)

    shared_task = None

    if environment.clearml_enabled:
        shared_task = Task.init(
            project_name=environment.clearml_project,
            task_name=f"{environment.dataset}-{sweep_name}-sweep",
            reuse_last_task_id=False,
            auto_connect_frameworks=True,
        )
        shared_task.connect(
            {
                "dataset": environment.dataset,
                "sweep": sweep_name,
                "configurations": SWEEPS[sweep_name],
                "parallel_experiments": parallel_experiments,
            },
            name="sweep",
        )

    multiprocessing_context = multiprocessing.get_context("spawn")
    shared_task_id = shared_task.id if shared_task is not None else None
    print(
        f"starting process pool with {parallel_experiments} worker(s)",
        flush=True,
    )

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=parallel_experiments,
        mp_context=multiprocessing_context,
    ) as executor:
        future_configurations = {}

        for configuration_index, sweep_configuration in enumerate(SWEEPS[sweep_name]):
            worker_position = configuration_index % parallel_experiments
            future = executor.submit(
                run_sweep_configuration,
                environment,
                base_hyperparameters,
                sweep_configuration,
                worker_position,
                shared_task_id,
            )
            future_configurations[future] = sweep_configuration

        failures = []

        for future in concurrent.futures.as_completed(future_configurations):
            sweep_configuration = future_configurations[future]

            try:
                completed_run = future.result()

            except BaseException as error:
                print(
                    "parent received failed sweep configuration "
                    + json.dumps(sweep_configuration, sort_keys=True),
                    flush=True,
                )
                traceback.print_exception(error)
                failures.append((sweep_configuration, error))
                continue

            print(f"completed {completed_run.run_name}", flush=True)

            if shared_task is not None:
                upload_completed_sweep_run(
                    shared_task,
                    completed_run,
                )

    if shared_task is not None:
        shared_task.close()

    if failures:
        failed_configurations = [
            configuration
            for configuration, _ in failures
        ]
        raise RuntimeError(
            "sweep configurations failed: "
            + json.dumps(failed_configurations, sort_keys=True)
        )


def prepare_sweep_datasets(sweep_name: str, environment: EnvironmentSettings):
    datasets = {
        configuration.get("dataset", environment.dataset)
        for configuration in SWEEPS[sweep_name]
    }

    for dataset in sorted(datasets):
        local_environment = replace(environment, dataset=dataset)
        print(f"preparing dataset {dataset}", flush=True)

        if dataset in ("cifar10", "cifar100"):
            load_torchvision_dataset(
                dataset,
                environment.data_directory,
                train=True,
            )
            load_torchvision_dataset(
                dataset,
                environment.data_directory,
                train=False,
            )
            print(f"dataset ready {dataset}", flush=True)
            continue

        if local_environment.imagenet_streaming:
            print(f"dataset ready {dataset} (streaming)", flush=True)
            continue

        print(f"loading dataset {dataset} train split", flush=True)
        load_imagenet_split(local_environment, "train")
        print(f"loading dataset {dataset} validation split", flush=True)
        load_imagenet_split(local_environment, "validation")
        print(f"dataset ready {dataset}", flush=True)


def main():
    configure_runtime_environment()

    arguments = parse_arguments()

    if arguments.print_sweep is not None:
        print_sweep(arguments.print_sweep)

        return

    environment = set_environment(arguments)
    hyperparameters = set_hyperparameters(arguments)

    if arguments.run_sweep is not None:
        run_sweep(
            arguments.run_sweep,
            environment,
            hyperparameters,
            arguments.parallel_experiments,
        )

        return

    if arguments.probe_dataset:
        probe_dataset(environment)

        return

    runtime = setup_training(environment, hyperparameters)
    run_training(runtime)


if __name__ == "__main__":
    main()
