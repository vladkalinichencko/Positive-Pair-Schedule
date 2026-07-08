#!/usr/bin/env python3
"""Figure-3-style CIFAR-10 visualization on the unit circle.

This script trains the same contrastive objective and bandwidth schedulers as
main.py, but replaces the projector output with two dimensions. It then plots:

1. distances between two augmented views of each validation image;
2. Gaussian KDE of all validation embeddings in R^2;
3. von Mises-Fisher KDE of their angles on S^1;
4. the same two density views for selected CIFAR-10 classes.

The plotting protocol follows Figure 3 of Wang & Isola (ICML 2020). Their
public repository provides the alignment/uniformity losses, but not the code
that generated that figure.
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
    selected_training_dataset = experiment.select_fraction(
        raw_training_dataset,
        arguments.data_fraction,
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
        propb_ema_beta=0.95,
        steps_per_epoch=arguments.steps_per_epoch,
        evaluation_every=arguments.epochs,
        evaluation_samples=0,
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
            loss, _, schedule_metrics = experiment.resolve_loss(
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
    positive_minimum = math.inf
    positive_sum = 0.0
    positive_count = 0
    background_norms = []
    shared_negative_gaps = []
    negative_distance_samples = []

    for first_view, second_view, _, _ in loader:
        _, first_embeddings = model(first_view.to(device, non_blocking=True))
        _, second_embeddings = model(second_view.to(device, non_blocking=True))
        first = F.normalize(first_embeddings.float(), dim=1).cpu()
        second = F.normalize(second_embeddings.float(), dim=1).cpu()
        batch_size = first.shape[0]

        positive_distance = (first - second).norm(dim=1)
        positive_minimum = min(positive_minimum, positive_distance.min().item())
        positive_sum += positive_distance.sum().item()
        positive_count += batch_size

        embeddings = torch.cat([first, second], dim=0)
        total = embeddings.shape[0]
        background_norms.append(embeddings.mean(dim=0).norm().item())

        self_mask = torch.eye(total, dtype=torch.bool)
        positive_mask = torch.zeros(total, total, dtype=torch.bool)
        anchor_index = torch.arange(batch_size)
        positive_mask[anchor_index, anchor_index + batch_size] = True
        positive_mask[anchor_index + batch_size, anchor_index] = True
        excluded = self_mask | positive_mask

        pairwise_distance = torch.cdist(embeddings, embeddings)
        negative_distance = pairwise_distance[~excluded]
        keep = torch.randperm(negative_distance.numel())[:2000]
        negative_distance_samples.append(negative_distance[keep])

        logits = (embeddings @ embeddings.t()) / tau
        logits = logits.masked_fill(excluded, float("-inf"))
        weights = torch.softmax(logits, dim=1)
        negative_centroids = weights @ embeddings
        first_centroid = negative_centroids[:batch_size]
        second_centroid = negative_centroids[batch_size:]
        gap = (first_centroid - second_centroid).norm(dim=1)
        shared_negative_gaps.append(gap / first_centroid.norm(dim=1).clamp_min(1e-8))

    shared_negative_gaps = torch.cat(shared_negative_gaps)
    negative_distance_samples = torch.cat(negative_distance_samples)

    return {
        "applied_sigma": float(sigma),
        "positive_distance_minimum": positive_minimum,
        "positive_distance_mean": positive_sum / max(1, positive_count),
        "background_mean_norm": float(np.mean(background_norms)),
        "shared_negative_gap_mean": float(shared_negative_gaps.mean()),
        "shared_negative_gaps": shared_negative_gaps,
        "negative_distances": negative_distance_samples,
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


def plot_assumption_checks(results: list[CircleResult], arguments):
    row_count = len(results)
    figure, axes = plt.subplots(row_count, 4, figsize=(20, 4.4 * row_count), squeeze=False)

    for row, result in enumerate(results):
        statistics = result.epoch_assumption_statistics
        epochs = range(1, len(statistics) + 1)
        shared_negative_gap = [item["shared_negative_gap_mean"] for item in statistics]
        background_norm = [item["background_mean_norm"] for item in statistics]
        positive_minimum = [item["positive_distance_minimum"] for item in statistics]
        positive_mean = [item["positive_distance_mean"] for item in statistics]
        applied_sigma = [item["applied_sigma"] for item in statistics]

        first_axis = axes[row][0]
        first_axis.plot(epochs, shared_negative_gap, color="#1674b8")
        first_axis.set(title=r"A1  $\|\mu^-_i-\mu^-_{i^+}\|/\|\mu^-\|$", xlabel="epoch")
        first_axis.set_ylabel(f"{result.configuration.name}\nrelative gap")
        first_axis.set_ylim(bottom=0)

        second_axis = axes[row][1]
        second_axis.plot(epochs, background_norm, color="#1674b8")
        second_axis.set(title=r"A2  $\|$batch mean$\|$", xlabel="epoch", ylabel="norm")
        second_axis.set_ylim(bottom=0)

        third_axis = axes[row][2]
        final = result.final_assumption_statistics
        third_axis.hist(
            final["negative_distances"].numpy(),
            bins=40, range=(0, 2), color="#d78a65", alpha=0.6, label="negative",
        )
        third_axis.hist(
            result.positive_pair_distances.numpy(),
            bins=40, range=(0, 2), color="#65a9d7", alpha=0.6, label="positive",
        )
        third_axis.set(title="A2  distances (final)", xlabel=r"$\ell_2$ distance", ylabel="count", xlim=(0, 2))
        third_axis.legend(fontsize=8)

        fourth_axis = axes[row][3]
        fourth_axis.plot(epochs, positive_minimum, color="#b81616", label=r"min $d_+$")
        fourth_axis.plot(epochs, positive_mean, color="#1674b8", label=r"mean $d_+$")
        fourth_axis.plot(epochs, applied_sigma, color="#3aa757", linestyle="--", label=r"applied $\sigma$")
        fourth_axis.set(title="A3  positive floor and bandwidth", xlabel="epoch")
        fourth_axis.set_ylim(bottom=0)
        fourth_axis.legend(fontsize=8)

    figure.suptitle("Mean-field assumption checks: A1, A2, A3", fontsize=16, fontweight="bold")
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    output_path = arguments.output_directory / "assumption_checks.png"
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)

    return output_path


def render_assumption_video(result: CircleResult, arguments):
    statistics = result.epoch_assumption_statistics
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    background_norm = [item["background_mean_norm"] for item in statistics]
    positive_minimum = [item["positive_distance_minimum"] for item in statistics]
    applied_sigma = [item["applied_sigma"] for item in statistics]

    def update_frame(epoch):
        for axis in axes:
            axis.clear()

        current = statistics[epoch]
        axes[0].hist(current["shared_negative_gaps"].numpy(), bins=40, color="#1674b8", alpha=0.75)
        axes[0].set(title="A1  shared-negative gap", xlabel="relative gap", ylabel="count")
        axes[1].hist(
            current["negative_distances"].numpy(),
            bins=40, range=(0, 2), color="#d78a65", alpha=0.6, label="negative",
        )
        axes[1].hist(
            result.epoch_positive_pair_distances[epoch].numpy(),
            bins=40, range=(0, 2), color="#65a9d7", alpha=0.6, label="positive",
        )
        axes[1].set(title="A2  distances", xlabel=r"$\ell_2$ distance", xlim=(0, 2))
        axes[1].legend(fontsize=8)
        prefix = range(1, epoch + 2)
        axes[2].plot(prefix, background_norm[: epoch + 1], color="#1674b8", label=r"A2 $\|$mean$\|$")
        axes[2].plot(prefix, positive_minimum[: epoch + 1], color="#b81616", label=r"A3 min $d_+$")
        axes[2].plot(prefix, applied_sigma[: epoch + 1], color="#3aa757", linestyle="--", label=r"$\sigma$")
        axes[2].set(title="A2 and A3 over training", xlabel="epoch", xlim=(1, max(2, len(statistics))))
        axes[2].set_ylim(bottom=0)
        axes[2].legend(fontsize=8)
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

    video_paths = [
        render_training_video(result, arguments)
        for result in results
    ]
    assumption_video_paths = [
        render_assumption_video(result, arguments)
        for result in results
    ]
    output_path = plot_results(results, arguments)
    assumption_path = plot_assumption_checks(results, arguments)
    for video_path in video_paths + assumption_video_paths:
        print(video_path)
    print(output_path)
    print(assumption_path)


if __name__ == "__main__":
    main()
