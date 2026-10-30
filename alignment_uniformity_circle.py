#!/usr/bin/env python3
"""Two-dimensional diagnostics on the unit circle (Appendix C of the paper).

This script trains the same contrastive objective and bandwidth schedulers as
main.py, but replaces the projector output with two dimensions. It then checks
the three assumptions of the mean-field model:

1. A1: the weighted negative terms of the two views of an image cancel, measured
   against the drift that moves the anchor;
2. A2: the background stays spread over the circle, shown as the embeddings and
   the batch mean, and as the distribution of pair distances against an ideal
   uniform sample;
3. the positive-pair distance keeps a strictly positive floor.

It also draws the Figure-3-style densities of Wang & Isola (ICML 2020):
distances between two augmented views, a Gaussian KDE of the embeddings in R^2,
a von Mises-Fisher KDE of their angles on S^1, and the same two views for
selected CIFAR-10 classes. Their public repository provides the alignment and
uniformity losses, but not the code that generated that figure.
"""

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

import main as experiment


SUPPORTED_SCHEDULES = (
    "static",
    "pps",
)
DEFAULT_CONFIGURATIONS = (
    "static:0.2",
    "pps:1.0",
)
SELECTED_CLASSES = (0, 3, 6, 9)
VIDEO_SAMPLES = 2000


@dataclass(frozen=True)
class CircleConfiguration:
    name: str
    schedule: str
    initial_temperature: float
    pps_alpha: float


@dataclass
class CircleResult:
    configuration: CircleConfiguration
    validation_embeddings: torch.Tensor
    validation_labels: torch.Tensor
    positive_pair_distances: torch.Tensor
    linear_probe_accuracy: float
    epoch_embeddings: list[torch.Tensor]
    epoch_positive_pair_distances: list[torch.Tensor]
    video_labels: torch.Tensor
    epoch_assumption_statistics: list[dict]
    final_assumption_statistics: dict


def parse_configuration(token: str, initial_temperature: float):
    parts = token.split(":")
    schedule = parts[0]

    if schedule not in SUPPORTED_SCHEDULES:
        raise argparse.ArgumentTypeError(
            f"Unknown schedule {schedule!r}; choose from {SUPPORTED_SCHEDULES}"
        )

    if len(parts) > 2:
        raise argparse.ArgumentTypeError(
            f"Use schedule:value, received {token!r}"
        )

    value = float(parts[1]) if len(parts) == 2 else None

    if schedule == "static":
        temperature = initial_temperature if value is None else value
        alpha = 1.0
        name = f"static_tau{temperature:.3g}"

    else:
        temperature = initial_temperature
        alpha = 1.0 if value is None else value
        name = f"pps_alpha{alpha:.3g}"

    return CircleConfiguration(
        name=name,
        schedule=schedule,
        initial_temperature=temperature,
        pps_alpha=alpha,
    )


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train CIFAR-10 representations on S^1 and reproduce a Figure-3-style analysis.",
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        default=DEFAULT_CONFIGURATIONS,
        metavar="SCHEDULE[:VALUE]",
        help="For static, VALUE is temperature; for PPS it is alpha (default 1).",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=experiment.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--initial-temperature", type=float, default=0.5)
    parser.add_argument("--data-fraction", type=float, default=0.1)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--number-of-workers", type=int, default=2)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--planar-bandwidth", type=float, default=0.08)
    parser.add_argument("--vmf-kappa", type=float, default=40.0)
    parser.add_argument("--kde-resolution", type=int, default=120)
    parser.add_argument(
        "--video",
        action="store_true",
        help="also render one MP4 per configuration; requires FFmpeg",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--data-directory", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("results/alignment_uniformity_circle"),
    )
    arguments = parser.parse_args()

    if not 0.0 < arguments.data_fraction <= 1.0:
        parser.error("--data-fraction must be in (0, 1]")

    if arguments.epochs <= 0 or arguments.probe_epochs <= 0:
        parser.error("epoch counts must be positive")

    arguments.configurations = [
        parse_configuration(token, arguments.initial_temperature)
        for token in arguments.configurations
    ]

    return arguments


def select_device(requested_device: str):
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")

    if requested_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return torch.device("mps")

    if requested_device == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def set_reproducibility():
    random.seed(experiment.RANDOM_SEED)
    np.random.seed(experiment.RANDOM_SEED)
    torch.manual_seed(experiment.RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(experiment.RANDOM_SEED)


def make_circle_model(device: torch.device):
    model = experiment.SimCLR(use_imagenet_stem=False)
    model.projector = nn.Sequential(
        nn.Linear(512, 512, bias=False),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Linear(512, 2, bias=False),
    )

    for module in model.projector:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    return model.to(device)


def make_loaders(arguments):
    training_transform, evaluation_transform = experiment.make_transforms("cifar10")
    raw_training_dataset = experiment.load_torchvision_dataset(
        "cifar10",
        arguments.data_directory,
        train=True,
    )
    raw_validation_dataset = experiment.load_torchvision_dataset(
        "cifar10",
        arguments.data_directory,
        train=False,
    )
    selected_training_count = max(1, int(len(raw_training_dataset) * arguments.data_fraction))
    selected_training_dataset = experiment.select_random_subset(
        raw_training_dataset,
        selected_training_count,
        seed=experiment.RANDOM_SEED,
    )
    generator = torch.Generator().manual_seed(experiment.RANDOM_SEED)

    training_loader = DataLoader(
        experiment.TwoViews(selected_training_dataset, training_transform),
        batch_size=arguments.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
        generator=generator,
    )
    memory_loader = DataLoader(
        experiment.SingleView(selected_training_dataset, evaluation_transform),
        batch_size=arguments.batch_size,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
    )
    validation_loader = DataLoader(
        experiment.SingleView(raw_validation_dataset, evaluation_transform),
        batch_size=arguments.batch_size,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
    )
    paired_validation_loader = DataLoader(
        experiment.TwoViews(raw_validation_dataset, training_transform),
        batch_size=arguments.batch_size,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
    )
    video_dataset = Subset(raw_validation_dataset, range(VIDEO_SAMPLES))
    video_loader = DataLoader(
        experiment.SingleView(video_dataset, evaluation_transform),
        batch_size=arguments.batch_size,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
    )
    paired_video_loader = DataLoader(
        experiment.TwoViews(video_dataset, training_transform),
        batch_size=arguments.batch_size,
        num_workers=arguments.number_of_workers,
        persistent_workers=arguments.number_of_workers > 0,
    )

    return (
        training_loader,
        memory_loader,
        validation_loader,
        paired_validation_loader,
        video_loader,
        paired_video_loader,
    )


def make_hyperparameters(configuration: CircleConfiguration, arguments):
    return experiment.TrainingHyperparameters(
        schedule=configuration.schedule,
        epochs=arguments.epochs,
        initial_temperature=configuration.initial_temperature,
        pps_alpha=configuration.pps_alpha,
        cosine_temperature_minimum=experiment.COSINE_SETTINGS["cifar10"][0],
        cosine_temperature_maximum=experiment.COSINE_SETTINGS["cifar10"][1],
        cosine_period=experiment.COSINE_SETTINGS["cifar10"][2],
        steps_per_epoch=arguments.steps_per_epoch,
        evaluation_every=arguments.epochs,
        evaluation_samples=0,
        probe_samples=0,
    )


def train_circle_encoder(configuration: CircleConfiguration, arguments, device: torch.device):
    set_reproducibility()
    (
        training_loader,
        memory_loader,
        validation_loader,
        paired_validation_loader,
        video_loader,
        paired_video_loader,
    ) = make_loaders(arguments)
    hyperparameters = make_hyperparameters(configuration, arguments)
    model = make_circle_model(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=arguments.learning_rate,
        momentum=experiment.SGD_MOMENTUM,
        weight_decay=experiment.WEIGHT_DECAY,
    )
    learning_rate_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        arguments.epochs,
    )
    bandwidth_scheduler = experiment.BandwidthScheduler(hyperparameters)
    epoch_embeddings = []
    epoch_positive_pair_distances = []
    epoch_assumption_statistics = []
    video_labels = None

    for epoch in range(arguments.epochs):
        model.train()
        progress = tqdm(
            training_loader,
            desc=f"{configuration.name} epoch {epoch + 1}/{arguments.epochs}",
            leave=False,
        )

        for step, (first_view, second_view, _, sample_indices) in enumerate(progress):
            if arguments.steps_per_epoch is not None and step >= arguments.steps_per_epoch:
                break

            first_view = first_view.to(device, non_blocking=True)
            second_view = second_view.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, first_embeddings = model(first_view)
            _, second_embeddings = model(second_view)
            loss, schedule_metrics = experiment.resolve_loss(
                hyperparameters,
                bandwidth_scheduler,
                first_embeddings,
                second_embeddings,
                sample_indices,
                individualized_temperature_loss=None,
                epoch=epoch,
            )
            loss.backward()
            optimizer.step()

            formula_metrics = experiment.calculate_formula_metrics(
                first_embeddings,
                second_embeddings,
                schedule_metrics["schedule/applied_sigma"],
                hyperparameters.pps_alpha,
            )
            bandwidth_scheduler.update_after_batch(formula_metrics)
            progress.set_postfix(
                loss=f"{loss.item():.3f}",
                tau=f"{schedule_metrics['schedule/applied_temperature']:.3f}",
            )

        learning_rate_scheduler.step()
        current_embeddings, video_labels = collect_circle_embeddings(model, video_loader, device)
        epoch_embeddings.append(current_embeddings)
        epoch_positive_pair_distances.append(
            collect_positive_pair_distances(model, paired_video_loader, device)
        )
        epoch_assumption_statistics.append(
            collect_assumption_statistics(model, paired_video_loader, device, bandwidth_scheduler.sigma)
        )

    final_assumption_statistics = collect_assumption_statistics(
        model,
        paired_validation_loader,
        device,
        bandwidth_scheduler.sigma,
    )
    memory_embeddings, memory_labels = collect_circle_embeddings(model, memory_loader, device)
    validation_embeddings, validation_labels = collect_circle_embeddings(model, validation_loader, device)
    positive_pair_distances = collect_positive_pair_distances(
        model,
        paired_validation_loader,
        device,
    )
    probe_accuracy = calculate_linear_probe_accuracy(
        memory_embeddings,
        memory_labels,
        validation_embeddings,
        validation_labels,
        arguments.probe_epochs,
        device,
    )

    result = CircleResult(
        configuration=configuration,
        validation_embeddings=validation_embeddings,
        validation_labels=validation_labels,
        positive_pair_distances=positive_pair_distances,
        linear_probe_accuracy=probe_accuracy,
        epoch_embeddings=epoch_embeddings,
        epoch_positive_pair_distances=epoch_positive_pair_distances,
        video_labels=video_labels,
        epoch_assumption_statistics=epoch_assumption_statistics,
        final_assumption_statistics=final_assumption_statistics,
    )
    save_run_artifacts(model, result, hyperparameters, arguments)

    return result


@torch.no_grad()
def collect_circle_embeddings(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    collected_embeddings = []
    collected_labels = []

    for images, labels in loader:
        _, embeddings = model(images.to(device, non_blocking=True))
        collected_embeddings.append(F.normalize(embeddings.float(), dim=1).cpu())
        collected_labels.append(labels.cpu())

    return torch.cat(collected_embeddings), torch.cat(collected_labels)


@torch.no_grad()
def collect_positive_pair_distances(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    collected_distances = []

    for first_view, second_view, _, _ in loader:
        _, first_embeddings = model(first_view.to(device, non_blocking=True))
        _, second_embeddings = model(second_view.to(device, non_blocking=True))
        normalized_first = F.normalize(first_embeddings.float(), dim=1)
        normalized_second = F.normalize(second_embeddings.float(), dim=1)
        collected_distances.append((normalized_first - normalized_second).norm(dim=1).cpu())

    return torch.cat(collected_distances)


@torch.no_grad()
def collect_assumption_statistics(model: nn.Module, loader: DataLoader, device: torch.device, sigma: float):
    model.eval()
    tau = max(float(sigma) ** 2, 1e-8)
    positive_square_sum = 0.0
    positive_count = 0
    background_means = []
    weighted_negative_gaps = []
    negative_distance_samples = []
    positive_distance_samples = []
    embedding_samples = []

    for first_view, second_view, _, _ in loader:
        _, first_embeddings = model(first_view.to(device, non_blocking=True))
        _, second_embeddings = model(second_view.to(device, non_blocking=True))
        first = F.normalize(first_embeddings.float(), dim=1).cpu()
        second = F.normalize(second_embeddings.float(), dim=1).cpu()
        batch_size = first.shape[0]

        positive_distance = (first - second).norm(dim=1)
        positive_distance_samples.append(positive_distance)
        positive_square_sum += positive_distance.pow(2).sum().item()
        positive_count += batch_size

        embeddings = torch.cat([first, second], dim=0)
        total = embeddings.shape[0]
        background_means.append(embeddings.mean(dim=0))
        embedding_samples.append(embeddings)

        self_mask = torch.eye(total, dtype=torch.bool)
        positive_index = torch.cat([
            torch.arange(batch_size) + batch_size,
            torch.arange(batch_size),
        ])
        pairwise_distance = torch.cdist(embeddings, embeddings)
        positive_mask = torch.zeros(total, total, dtype=torch.bool)
        positive_mask[torch.arange(total), positive_index] = True
        excluded = self_mask | positive_mask
        negative_distance = pairwise_distance[~excluded]
        keep = torch.randperm(negative_distance.numel())[:2000]
        negative_distance_samples.append(negative_distance[keep])

        logits = (embeddings @ embeddings.t()) / tau
        logits = logits.masked_fill(self_mask, float("-inf"))
        weights = torch.softmax(logits, dim=1)
        positive_weight = weights[torch.arange(total), positive_index]
        weighted_sum = weights @ embeddings
        positive_term = positive_weight.unsqueeze(1) * embeddings[positive_index]
        negative_term = weighted_sum - positive_term
        first_term = negative_term[:batch_size]
        second_term = negative_term[batch_size:]
        gap = (first_term - second_term).norm(dim=1)
        one_minus_positive = (1.0 - positive_weight).clamp_min(1e-8)
        negative_centroid = negative_term / one_minus_positive.unsqueeze(1)
        drift = embeddings[positive_index] - negative_centroid
        drive = one_minus_positive * drift.norm(dim=1)
        weighted_negative_gaps.append(gap / drive[:batch_size].clamp_min(1e-8))

    weighted_negative_gaps = torch.cat(weighted_negative_gaps)
    negative_distance_samples = torch.cat(negative_distance_samples)
    positive_distance_samples = torch.cat(positive_distance_samples)
    embedding_samples = torch.cat(embedding_samples)
    keep_points = torch.randperm(embedding_samples.shape[0])[:VIDEO_SAMPLES]
    background_mean = torch.stack(background_means).mean(dim=0)

    return {
        "applied_sigma": float(sigma),
        "positive_rms": math.sqrt(positive_square_sum / max(1, positive_count)),
        "background_mean": background_mean,
        "background_mean_norm": float(background_mean.norm()),
        "weighted_negative_gap_mean": float(weighted_negative_gaps.mean()),
        "negative_distances": negative_distance_samples,
        "positive_distances": positive_distance_samples,
        "embeddings": embedding_samples[keep_points],
    }


def calculate_linear_probe_accuracy(
    memory_embeddings: torch.Tensor,
    memory_labels: torch.Tensor,
    validation_embeddings: torch.Tensor,
    validation_labels: torch.Tensor,
    epochs: int,
    device: torch.device,
):
    classifier = nn.Linear(2, 10).to(device)
    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=0.001,
        betas=(0.5, 0.999),
    )
    training_dataset = TensorDataset(memory_embeddings, memory_labels)
    training_loader = DataLoader(
        training_dataset,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(experiment.RANDOM_SEED),
    )

    classifier.train()

    for _ in range(epochs):
        for embeddings, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(embeddings.to(device))
            loss = F.cross_entropy(logits, labels.to(device))
            loss.backward()
            optimizer.step()

    classifier.eval()

    with torch.no_grad():
        predictions = classifier(validation_embeddings.to(device)).argmax(dim=1).cpu()

    return 100.0 * (predictions == validation_labels).float().mean().item()


def save_run_artifacts(
    model: nn.Module,
    result: CircleResult,
    hyperparameters: experiment.TrainingHyperparameters,
    arguments,
):
    run_directory = arguments.output_directory / result.configuration.name
    run_directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "configuration": asdict(result.configuration),
            "hyperparameters": asdict(hyperparameters),
        },
        run_directory / "checkpoint.pt",
    )
    torch.save(
        {
            "validation_embeddings": result.validation_embeddings,
            "validation_labels": result.validation_labels,
            "positive_pair_distances": result.positive_pair_distances,
        },
        run_directory / "figure_data.pt",
    )
    torch.save(
        {
            "epoch_embeddings": result.epoch_embeddings,
            "epoch_positive_pair_distances": result.epoch_positive_pair_distances,
            "labels": result.video_labels,
        },
        run_directory / "trajectory.pt",
    )
    metrics = {
        "linear_probe_accuracy": result.linear_probe_accuracy,
        "mean_positive_pair_distance": result.positive_pair_distances.mean().item(),
    }
    (run_directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def gaussian_kde_2d(points: torch.Tensor, resolution: int, bandwidth: float):
    axis = torch.linspace(-1.15, 1.15, resolution)
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
    density = torch.zeros(len(grid))
    denominator = 2.0 * bandwidth**2

    for point_batch in points.float().split(512):
        distance_squared = (grid[:, None, :] - point_batch[None, :, :]).square().sum(dim=2)
        density += torch.exp(-distance_squared / denominator).sum(dim=1)

    density /= max(1, len(points))
    density = density.reshape(resolution, resolution)
    density /= density.max().clamp_min(1e-12)

    return axis.numpy(), density.numpy()


def vmf_kde(angles: torch.Tensor, kappa: float, resolution: int = 512):
    query_angles = torch.linspace(-math.pi, math.pi, resolution)
    density = torch.zeros_like(query_angles)

    for angle_batch in angles.float().split(1024):
        angular_difference = query_angles[:, None] - angle_batch[None, :]
        density += torch.exp(kappa * (torch.cos(angular_difference) - 1.0)).sum(dim=1)

    density /= max(1, len(angles))
    density /= density.max().clamp_min(1e-12)

    return query_angles.numpy(), density.numpy()


def draw_planar_density(axis, embeddings: torch.Tensor, resolution: int, bandwidth: float, title: str):
    coordinates, density = gaussian_kde_2d(embeddings, resolution, bandwidth)
    axis.contourf(
        coordinates,
        coordinates,
        density,
        levels=np.linspace(0.05, 1.0, 20),
        cmap="viridis",
        alpha=0.9,
    )
    axis.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.25", linewidth=0.8))
    axis.set(
        title=title,
        xlim=(-1.15, 1.15),
        ylim=(-1.15, 1.15),
        aspect="equal",
    )
    axis.set_xticks((-1, 0, 1))
    axis.set_yticks((-1, 0, 1))


def draw_angular_density(axis, embeddings: torch.Tensor, kappa: float):
    angles = torch.atan2(embeddings[:, 1], embeddings[:, 0])
    query_angles, density = vmf_kde(angles, kappa)
    axis.fill_between(query_angles, density, color="#65a9d7", alpha=0.45)
    axis.plot(query_angles, density, color="#1674b8", linewidth=1.5)
    axis.set_xlim(-math.pi, math.pi)
    axis.set_ylim(0, 1.05)
    axis.set_xticks((-math.pi, 0, math.pi), labels=("-π", "0", "π"))
    axis.set_yticks(())
    axis.set_xlabel("Angles")


def plot_results(results: list[CircleResult], arguments):
    row_count = len(results)
    figure = plt.figure(figsize=(18, 4.8 * row_count))
    grid = figure.add_gridspec(
        3 * row_count,
        6,
        height_ratios=[3, 1, 0.35] * row_count,
        hspace=0.5,
        wspace=0.28,
    )

    for row, result in enumerate(results):
        top_row = 3 * row
        embeddings = result.validation_embeddings
        labels = result.validation_labels
        histogram_axis = figure.add_subplot(grid[top_row : top_row + 2, 0])
        histogram_axis.hist(
            result.positive_pair_distances.numpy(),
            bins=20,
            range=(0, 2),
            color="#91bad5",
            edgecolor="#5f7f91",
            alpha=0.8,
        )
        mean_distance = result.positive_pair_distances.mean().item()
        histogram_axis.axvline(
            mean_distance,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Mean {mean_distance:.3f}",
        )
        histogram_axis.set(
            title="Alignment\nPositive Pair Feature Distances",
            xlabel=r"$\ell_2$ Distances",
            ylabel="Counts",
            xlim=(0, 2),
        )
        histogram_axis.legend(frameon=True, fontsize=8)

        density_groups = [("Feature Distribution", embeddings)]

        for class_label in SELECTED_CLASSES:
            density_groups.append(
                (f"Class {class_label}", embeddings[labels == class_label])
            )

        for column, (title, group_embeddings) in enumerate(density_groups, start=1):
            planar_axis = figure.add_subplot(grid[top_row, column])
            angular_axis = figure.add_subplot(grid[top_row + 1, column])
            draw_planar_density(
                planar_axis,
                group_embeddings,
                arguments.kde_resolution,
                arguments.planar_bandwidth,
                title,
            )
            draw_angular_density(
                angular_axis,
                group_embeddings,
                arguments.vmf_kappa,
            )

        caption_axis = figure.add_subplot(grid[top_row + 2, :])
        caption_axis.axis("off")
        caption_axis.text(
            0.5,
            0.5,
            (
                f"{result.configuration.name}. "
                f"Linear classification validation accuracy: "
                f"{result.linear_probe_accuracy:.2f}%."
            ),
            transform=caption_axis.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )

    figure.suptitle(
        r"CIFAR-10 representations on $S^1$: alignment and uniformity",
        fontsize=18,
        fontweight="bold",
        y=0.998,
    )
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    output_path = arguments.output_directory / "alignment_uniformity_circle.png"
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return output_path


def video_gaussian_kde_2d(points: torch.Tensor, resolution: int, bandwidth: float):
    histogram, _, _ = np.histogram2d(
        points[:, 1].numpy(),
        points[:, 0].numpy(),
        bins=resolution,
        range=((-1.15, 1.15), (-1.15, 1.15)),
    )
    bin_width = 2.3 / resolution
    sigma_pixels = bandwidth / bin_width
    radius = max(1, math.ceil(3 * sigma_pixels))
    coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coordinates / sigma_pixels).square())
    kernel /= kernel.sum()
    density = torch.from_numpy(histogram).float()[None, None]
    density = F.conv2d(density, kernel[None, None, :, None], padding=(radius, 0))
    density = F.conv2d(density, kernel[None, None, None, :], padding=(0, radius))[0, 0]
    density /= density.max().clamp_min(1e-12)

    return density.numpy()


def video_vmf_kde(embeddings: torch.Tensor, kappa: float, resolution: int = 256):
    angles = torch.atan2(embeddings[:, 1], embeddings[:, 0]).numpy()
    histogram, edges = np.histogram(angles, bins=resolution, range=(-math.pi, math.pi))
    offsets = 2 * math.pi * np.arange(resolution) / resolution
    kernel = np.exp(kappa * (np.cos(offsets) - 1.0))
    density = np.fft.irfft(np.fft.rfft(histogram) * np.fft.rfft(kernel), n=resolution)
    density = np.maximum(density, 0)
    density /= max(density.max(), 1e-12)
    query_angles = 0.5 * (edges[:-1] + edges[1:])

    return query_angles, density


def draw_video_planar_density(axis, embeddings: torch.Tensor, arguments, title: str):
    density = video_gaussian_kde_2d(
        embeddings,
        arguments.kde_resolution,
        arguments.planar_bandwidth,
    )
    axis.imshow(
        density,
        extent=(-1.15, 1.15, -1.15, 1.15),
        origin="lower",
        cmap="viridis",
        vmin=0.05,
        vmax=1.0,
        interpolation="bilinear",
    )
    axis.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.25", linewidth=0.8))
    axis.set(
        title=title,
        xlim=(-1.15, 1.15),
        ylim=(-1.15, 1.15),
        aspect="equal",
    )
    axis.set_xticks((-1, 0, 1))
    axis.set_yticks((-1, 0, 1))


def draw_video_angular_density(axis, embeddings: torch.Tensor, kappa: float):
    query_angles, density = video_vmf_kde(embeddings, kappa)
    axis.fill_between(query_angles, density, color="#65a9d7", alpha=0.45)
    axis.plot(query_angles, density, color="#1674b8", linewidth=1.5)
    axis.set_xlim(-math.pi, math.pi)
    axis.set_ylim(0, 1.05)
    axis.set_xticks((-math.pi, 0, math.pi), labels=("-π", "0", "π"))
    axis.set_yticks(())
    axis.set_xlabel("Angles")


def render_training_video(result: CircleResult, arguments):
    figure = plt.figure(figsize=(18, 4.8))
    grid = figure.add_gridspec(
        2,
        6,
        height_ratios=(3, 1),
        hspace=0.42,
        wspace=0.28,
    )
    histogram_axis = figure.add_subplot(grid[:, 0])
    planar_axes = [figure.add_subplot(grid[0, column]) for column in range(1, 6)]
    angular_axes = [figure.add_subplot(grid[1, column]) for column in range(1, 6)]

    def update_frame(epoch):
        embeddings = result.epoch_embeddings[epoch]
        distances = result.epoch_positive_pair_distances[epoch]
        labels = result.video_labels
        histogram_axis.clear()
        histogram_axis.hist(
            distances.numpy(),
            bins=20,
            range=(0, 2),
            color="#91bad5",
            edgecolor="#5f7f91",
            alpha=0.8,
        )
        mean_distance = distances.mean().item()
        histogram_axis.axvline(
            mean_distance,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Mean {mean_distance:.3f}",
        )
        histogram_axis.set(
            title="Alignment\nPositive Pair Feature Distances",
            xlabel=r"$\ell_2$ Distances",
            ylabel="Counts",
            xlim=(0, 2),
        )
        histogram_axis.legend(frameon=True, fontsize=8)
        density_groups = [("Feature Distribution", embeddings)]

        for class_label in SELECTED_CLASSES:
            density_groups.append(
                (f"Class {class_label}", embeddings[labels == class_label])
            )

        for planar_axis, angular_axis, (title, group_embeddings) in zip(
            planar_axes,
            angular_axes,
            density_groups,
        ):
            planar_axis.clear()
            angular_axis.clear()
            draw_video_planar_density(planar_axis, group_embeddings, arguments, title)
            draw_video_angular_density(angular_axis, group_embeddings, arguments.vmf_kappa)

        figure.suptitle(
            f"{result.configuration.name} — epoch {epoch + 1}/{arguments.epochs}",
            fontsize=16,
            fontweight="bold",
        )

    video = animation.FuncAnimation(
        figure,
        update_frame,
        frames=arguments.epochs,
        interval=100,
        blit=False,
    )
    run_directory = arguments.output_directory / result.configuration.name
    run_directory.mkdir(parents=True, exist_ok=True)
    output_path = run_directory / "alignment_uniformity_training.mp4"
    video.save(
        output_path,
        writer=animation.FFMpegWriter(fps=10, bitrate=5000),
        dpi=140,
    )
    plt.close(figure)

    return output_path


def ideal_uniform_pair_distances(count: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    angle = torch.rand(count, generator=generator) * 2 * math.pi
    return (2 * torch.sin(angle / 2).abs())


def draw_assumption_row(axes_row, result: CircleResult, statistics: list[dict], upto: int):
    current = statistics[upto]
    epochs = range(1, upto + 2)
    weighted_gap = [item["weighted_negative_gap_mean"] for item in statistics[: upto + 1]]
    positive_rms = [item["positive_rms"] for item in statistics[: upto + 1]]
    applied_sigma = [item["applied_sigma"] for item in statistics[: upto + 1]]
    total_epochs = len(statistics)

    first_axis = axes_row[0]
    first_axis.plot(epochs, weighted_gap, color="#1674b8")
    first_axis.set(title=r"A1  $\|(1{-}w^+_i)\mu^-_i-(1{-}w^+_{i^+})\mu^-_{i^+}\|\,/\,(1{-}w^+_i)\|V_i\|$", xlabel="epoch")
    first_axis.set_ylabel(f"{result.configuration.name}\nresidual / drift")
    first_axis.set_xlim(1, max(2, total_epochs))
    first_axis.set_ylim(bottom=0)

    second_axis = axes_row[1]
    circle_angle = np.linspace(0, 2 * np.pi, 256)
    second_axis.plot(np.cos(circle_angle), np.sin(circle_angle), color="#bbbbbb", linewidth=1, zorder=1)
    points = current["embeddings"].numpy()
    second_axis.scatter(points[:, 0], points[:, 1], s=4, alpha=0.25, color="#1674b8", zorder=2)
    mean_vector = current["background_mean"].numpy()
    second_axis.scatter([0], [0], marker="o", s=40, color="#999999", zorder=3, label="ideal mean (origin)")
    second_axis.scatter([mean_vector[0]], [mean_vector[1]], marker="x", s=80, color="#b81616", zorder=4,
                        label=f"batch mean (norm {np.linalg.norm(mean_vector):.2f})")
    second_axis.set(title=r"A2  embeddings on $S^1$, mean vs origin", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
    second_axis.set_aspect("equal")
    second_axis.legend(fontsize=7, loc="upper right")

    third_axis = axes_row[2]
    negative = current["negative_distances"].numpy()
    positive = current["positive_distances"].numpy()
    ideal = ideal_uniform_pair_distances(len(negative)).numpy()
    relative = lambda values: np.arange(len(values)) / max(1, len(values) - 1)
    third_axis.scatter(relative(ideal), ideal, s=2, alpha=0.25, color="#bbbbbb", label="ideal uniform pairs")
    third_axis.scatter(relative(negative), negative, s=2, alpha=0.3, color="#d78a65",
                       label=r"negative $\|z_i-z_j\|$, $j\ne i,i^+$")
    third_axis.scatter(relative(positive), positive, s=2, alpha=0.5, color="#1674b8",
                       label=r"positive $\|z_i-z_{i^+}\|$")
    third_axis.set(title="A2/A3  per-pair distances (unsorted)", xlabel="sample fraction", ylabel=r"$\ell_2$ distance",
                   ylim=(0, 2.1), xlim=(0, 1))
    third_axis.legend(fontsize=7, loc="center right")

    fourth_axis = axes_row[3]
    fourth_axis.plot(epochs, positive_rms, color="#1674b8", label=r"$\sqrt{p}$ (PPS signal)")
    fourth_axis.set(title=r"A3  $\sqrt{p}$ stays above zero", xlabel="epoch")
    fourth_axis.set_xlim(1, max(2, total_epochs))
    fourth_axis.set_ylim(bottom=0)
    fourth_axis.legend(fontsize=8)


def save_single_assumption_figures(result: CircleResult, arguments):
    statistics = result.epoch_assumption_statistics
    run_directory = arguments.output_directory / result.configuration.name
    run_directory.mkdir(parents=True, exist_ok=True)
    names = ("assumption_a1.png", "assumption_a2_circle.png", "assumption_a2_pairs.png", "assumption_a3.png")
    paths = []
    for index, name in enumerate(names):
        helper_figure, helper_axes = plt.subplots(1, 4, figsize=(22, 4.8))
        draw_assumption_row(helper_axes, result, statistics, len(statistics) - 1)
        source_axis = helper_axes[index]
        source_axis.set_ylabel(source_axis.get_ylabel().split("\n")[-1])
        helper_figure.savefig(
            run_directory / name, dpi=170,
            bbox_inches=source_axis.get_tightbbox(helper_figure.canvas.get_renderer()).transformed(
                helper_figure.dpi_scale_trans.inverted()
            ).expanded(1.06, 1.10),
        )
        plt.close(helper_figure)
        paths.append(run_directory / name)
    torch.save(
        {"epoch_assumption_statistics": statistics, "final_assumption_statistics": result.final_assumption_statistics},
        run_directory / "assumption_statistics.pt",
    )
    return paths


def plot_assumption_checks(results: list[CircleResult], arguments):
    row_count = len(results)
    figure, axes = plt.subplots(row_count, 4, figsize=(22, 4.8 * row_count), squeeze=False)

    for row, result in enumerate(results):
        statistics = result.epoch_assumption_statistics
        draw_assumption_row(axes[row], result, statistics, len(statistics) - 1)
        save_single_assumption_figures(result, arguments)

    figure.suptitle("Mean-field assumption checks: A1, A2, A3", fontsize=16, fontweight="bold")
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    output_path = arguments.output_directory / "assumption_checks.png"
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)

    return output_path


def render_assumption_video(result: CircleResult, arguments):
    statistics = result.epoch_assumption_statistics
    figure, axes = plt.subplots(1, 4, figsize=(22, 4.8))

    def update_frame(epoch):
        for axis in axes:
            axis.clear()
        draw_assumption_row(axes, result, statistics, epoch)
        figure.suptitle(
            f"{result.configuration.name} — epoch {epoch + 1}/{len(statistics)}",
            fontsize=15, fontweight="bold",
        )

    video = animation.FuncAnimation(figure, update_frame, frames=len(statistics), interval=100, blit=False)
    run_directory = arguments.output_directory / result.configuration.name
    run_directory.mkdir(parents=True, exist_ok=True)
    output_path = run_directory / "assumption_checks_training.mp4"
    video.save(output_path, writer=animation.FFMpegWriter(fps=10, bitrate=5000), dpi=140)
    plt.close(figure)

    return output_path


def main():
    arguments = parse_arguments()
    device = select_device(arguments.device)
    print(f"device={device}", flush=True)
    results = []

    for configuration in arguments.configurations:
        print(f"training {configuration.name}", flush=True)
        result = train_circle_encoder(configuration, arguments, device)
        results.append(result)

    output_path = plot_results(results, arguments)
    assumption_path = plot_assumption_checks(results, arguments)

    if arguments.video:
        video_paths = [
            render_training_video(result, arguments)
            for result in results
        ]
        assumption_video_paths = [
            render_assumption_video(result, arguments)
            for result in results
        ]

        for video_path in video_paths + assumption_video_paths:
            print(video_path)

    print(output_path)
    print(assumption_path)


if __name__ == "__main__":
    main()
