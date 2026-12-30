"""Downstream and geometry metrics for the contrastive runs of the paper.

Each metric is evaluated on the normalized encoder representation, the 512-d
output of the ResNet-18 before the projector, unless its docstring says
otherwise. The embeddings are the 128-d unit-norm projector outputs.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

KNN_NEIGHBOURS = 20

LINEAR_PROBE_MAX_ITERATIONS = 1000
LINEAR_PROBE_L2_PENALTY = 1.0
LINEAR_PROBE_EPSILON = 1e-6

RANKME_EPSILON = 1e-7

MANY_SHOT_MINIMUM = 100
FEW_SHOT_MAXIMUM = 20


@dataclass(frozen=True)
class Features:
    representations: torch.Tensor
    embeddings: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class LinearProbe:
    classifier: nn.Linear
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor


@torch.no_grad()
def collect_features(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    collected_representations = []
    collected_embeddings = []
    collected_labels = []

    for images, labels in loader:
        representations, embeddings = model(images.to(device))
        collected_representations.append(F.normalize(representations.float(), dim=1).cpu())
        collected_embeddings.append(embeddings.float().cpu())
        collected_labels.append(labels.cpu())

    model.train()
    features = Features(
        representations=torch.cat(collected_representations),
        embeddings=torch.cat(collected_embeddings),
        labels=torch.cat(collected_labels),
    )

    return features


@torch.no_grad()
def calculate_knn_predictions(
    memory: Features,
    query: Features,
    class_count: int,
    neighbour_count: int = KNN_NEIGHBOURS,
):
    neighbour_count = min(neighbour_count, len(memory.representations))
    collected_predictions = []

    for start_index in range(0, len(query.representations), 512):
        query_features = query.representations[start_index : start_index + 512]
        neighbour_indices = (query_features @ memory.representations.T).topk(
            neighbour_count,
            dim=1,
        ).indices
        class_votes = F.one_hot(
            memory.labels[neighbour_indices],
            num_classes=class_count,
        ).sum(dim=1)
        collected_predictions.append(class_votes.argmax(dim=1))

    predictions = torch.cat(collected_predictions)

    return predictions


def calculate_knn_accuracy(
    memory: Features,
    query: Features,
    class_count: int,
    neighbour_count: int = KNN_NEIGHBOURS,
):
    predictions = calculate_knn_predictions(memory, query, class_count, neighbour_count)
    accuracy = 100.0 * (predictions == query.labels).float().mean().item()

    return accuracy


def calculate_linear_probe_accuracy(
    training: Features,
    query: Features,
    class_count: int,
    device: torch.device,
):
    """Multinomial logistic regression trained to convergence on the training set."""
    linear_probe = fit_linear_probe(training, class_count, device)
    predictions = predict_linear_probe(linear_probe, query.representations, device)
    accuracy = 100.0 * (predictions == query.labels).float().mean().item()

    return accuracy


def fit_linear_probe(training: Features, class_count: int, device: torch.device):
    # Standardised features, full-batch L-BFGS until the gradient vanishes, and the
    # L2 penalty of scikit-learn's default C = 1, which divides the weight norm by 2n.
    training_features = training.representations.to(device).float()
    feature_mean = training_features.mean(dim=0)
    feature_scale = training_features.std(dim=0).clamp_min(LINEAR_PROBE_EPSILON)
    training_features = (training_features - feature_mean) / feature_scale
    training_labels = training.labels.to(device)
    classifier = nn.Linear(training_features.shape[1], class_count).to(device)
    optimizer = torch.optim.LBFGS(
        classifier.parameters(),
        max_iter=LINEAR_PROBE_MAX_ITERATIONS,
        history_size=20,
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(classifier(training_features), training_labels)
        loss = loss + LINEAR_PROBE_L2_PENALTY * classifier.weight.square().sum() / (
            2 * len(training_features)
        )
        loss.backward()

        return loss

    with torch.enable_grad():
        optimizer.step(closure)

    linear_probe = LinearProbe(
        classifier=classifier,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
    )

    return linear_probe


@torch.no_grad()
def predict_linear_probe(linear_probe: LinearProbe, features: torch.Tensor, device: torch.device):
    classifier = linear_probe.classifier
    standardized_features = (
        features.to(device).float() - linear_probe.feature_mean
    ) / linear_probe.feature_scale
    predictions = classifier(standardized_features).argmax(dim=1).cpu()

    return predictions


@torch.no_grad()
def effective_rank(embeddings: torch.Tensor):
    """Roy & Vetterli effective rank of the centred, unit-norm embeddings."""
    normalized_embeddings = F.normalize(embeddings.float(), dim=1)
    centered_embeddings = normalized_embeddings - normalized_embeddings.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered_embeddings)
    singular_value_probabilities = singular_values / singular_values.sum().clamp_min(1e-12)
    entropy = -(
        singular_value_probabilities * singular_value_probabilities.clamp_min(1e-12).log()
    ).sum()

    return entropy.exp().item()


@torch.no_grad()
def rankme(features: torch.Tensor):
    """RankMe of Garrido et al. (2023): uncentred singular values, L1 normalised."""
    singular_values = torch.linalg.svdvals(features.float())
    singular_value_probabilities = (
        singular_values / singular_values.sum().clamp_min(1e-12) + RANKME_EPSILON
    )
    entropy = -(singular_value_probabilities * singular_value_probabilities.log()).sum()

    return entropy.exp().item()


def frequency_splits(
    training_labels: torch.Tensor,
    query_labels: torch.Tensor,
    class_count: int | None = None,
):
    """Many/medium/few masks of the query labels by the number of training images per class."""
    minimum_length = max(
        int(training_labels.max().item()) + 1 if training_labels.numel() else 0,
        int(query_labels.max().item()) + 1 if query_labels.numel() else 0,
        class_count or 0,
    )
    class_counts = torch.bincount(training_labels, minlength=minimum_length)
    query_counts = class_counts[query_labels]
    split_masks = {
        "many": query_counts > MANY_SHOT_MINIMUM,
        "medium": (query_counts >= FEW_SHOT_MAXIMUM) & (query_counts <= MANY_SHOT_MINIMUM),
        "few": query_counts < FEW_SHOT_MAXIMUM,
    }

    return split_masks
