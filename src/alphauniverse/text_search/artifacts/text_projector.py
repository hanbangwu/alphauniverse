import json
from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    MODALITY_MODES,
    SEED,
    TEXT_VIEW_COUNT,
    VIEW_KINDS,
    VIEW_TYPES,
    WANDB_ENTITY,
    WANDB_MODE,
    WANDB_PROJECT,
    WEMM_DIM,
    device,
    load_arrays,
    save_arrays,
)
from alphauniverse.encoding.store import rows
from alphauniverse.search.artifacts.whole_mode_index import stored_means
from alphauniverse.text_search.artifacts import text_views

if TYPE_CHECKING:
    from alphauniverse.build import Build

KIND_WIDTH = 16
BATCH = 512
TRAINING_STEPS = 100_000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
DECAY = 0.999
GALAXIES = 1024


class TextProjectorWeights(Protocol):
    """The text projector's weights."""

    @abstractmethod
    def weights(self) -> dict[str, np.ndarray]:
        """The ``TextProjector``'s ``state_dict``."""

    @abstractmethod
    def save(self, weights: dict[str, np.ndarray]) -> None:
        """Write a ``TextProjector``'s ``state_dict``."""


class TextProjectorFiles:
    def __init__(self, root: str) -> None:
        self.root = root

    def weights(self) -> dict[str, np.ndarray]:
        return load_arrays(self.root, "text_projector")

    def save(self, weights: dict[str, np.ndarray]) -> None:
        save_arrays(self.root, "text_projector", weights)


class HeldOut(NamedTuple):
    galaxies: torch.Tensor
    owners: torch.Tensor
    view_types: torch.Tensor
    directions: torch.Tensor


def view_modalities() -> torch.Tensor:
    """Each view type's position in ``MODALITY_MODES``."""
    return torch.tensor([list(MODALITY_MODES).index(name) for _, name in VIEW_TYPES])


class TextProjector(nn.Module):
    """Maps a galaxy's mean vector in an AION modality to the WeMM-Embedding
    embedding of its views of one type, less the type's mean, at unit length."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "offset", torch.zeros(len(MODALITY_MODES), AION_EMBEDDING_DIM)
        )
        self.register_buffer("scale", torch.ones(len(MODALITY_MODES)))
        self.register_buffer("modalities", view_modalities(), persistent=False)
        self.kind = nn.Embedding(len(VIEW_TYPES), KIND_WIDTH)
        self.layers = nn.Sequential(
            nn.Linear(AION_EMBEDDING_DIM + KIND_WIDTH, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, WEMM_DIM),
        )

    def forward(self, vectors: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """``vectors``: each row's mean vector in its view type's AION modality."""
        modality = self.modalities[kind]
        standardized = (vectors.float() - self.offset[modality]) / self.scale[
            modality, None
        ]
        return self.layers(torch.cat([standardized, self.kind(kind)], dim=-1))

    def standardize(self, means: torch.Tensor) -> None:
        """Center and scale each modality's inputs to unit variance over ``means``."""
        for modality in range(len(MODALITY_MODES)):
            found = means[:, modality].float()
            self.offset[modality] = found.mean(dim=0)
            self.scale[modality] = (
                (found - self.offset[modality]).square().mean().sqrt()
            )


def views(
    build: "Build", table: pa.Table
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    embedding = table.column("embedding").combine_chunks().flatten().to_numpy()
    return (
        torch.tensor(
            rows(build.tokens, table.column("object_id")), device=device()
        ).long(),
        torch.tensor(table.column("view_type").to_numpy(), device=device()).long(),
        torch.tensor(embedding.reshape(len(table), WEMM_DIM), device=device()).float(),
    )


def residuals(
    mean: torch.Tensor, view_types: torch.Tensor, embeddings: torch.Tensor
) -> torch.Tensor:
    return F.normalize(embeddings - mean[view_types], dim=-1)


def training_weights(view_types: torch.Tensor) -> torch.Tensor:
    draws = torch.tensor(
        [
            text_views.SAMPLE_WEIGHTS[name] if kind == "sample" else 1
            for kind, name in VIEW_TYPES
        ],
        device=view_types.device,
    )
    return 1 / draws[view_types]


def step(
    network: TextProjector,
    average: AveragedModel,
    optimizer: torch.optim.Optimizer,
    weights: torch.Tensor,
    inputs: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
) -> None:
    target, *conditions = inputs(torch.multinomial(weights, BATCH, replacement=True))
    loss = ((network(*conditions) - target) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    average.update_parameters(network)


@torch.no_grad()
def predicted(network: TextProjector, means: torch.Tensor) -> torch.Tensor:
    """Every view type's prediction for each galaxy, from its mean vectors
    (galaxies × ``MODALITY_MODES`` × 768): view types × galaxies × ``WEMM_DIM``."""
    found = torch.empty(len(VIEW_TYPES), len(means), WEMM_DIM, device=means.device)
    for kind in range(len(VIEW_TYPES)):
        found[kind] = network(
            means[:, network.modalities[kind]],
            torch.full((len(means),), kind, device=means.device),
        )
    return found


def identification(
    network: TextProjector, held: HeldOut, means: torch.Tensor
) -> torch.Tensor:
    predictions = predicted(network, means[held.galaxies])
    own = torch.searchsorted(held.galaxies, held.owners)
    beaten = torch.empty(len(held.owners), device=means.device)
    for kind in held.view_types.unique():
        chosen = held.view_types == kind
        scores = held.directions[chosen] @ predictions[kind].T
        mine = scores.gather(1, own[chosen, None])
        below = (scores < mine).sum(dim=1) + ((scores == mine).sum(dim=1) - 1) / 2
        beaten[chosen] = below / (len(held.galaxies) - 1)
    sums = beaten.new_zeros(len(VIEW_TYPES)).index_add_(0, held.view_types, beaten)
    return sums / torch.bincount(held.view_types, minlength=len(VIEW_TYPES))


def evaluated(build: "Build", mean: torch.Tensor) -> HeldOut:
    owners, view_types, found = views(build, build.text_views.held_out())
    return HeldOut(
        owners.unique(), owners, view_types, residuals(mean, view_types, found)
    )


def per_type(found: torch.Tensor) -> dict[str, float]:
    values = found.cpu().numpy()
    return {"mean": round(float(np.nanmean(values)), 4)} | {
        f"{kind} {name}": round(float(value), 4)
        for (kind, name), value in zip(VIEW_TYPES, values, strict=True)
        if np.isfinite(value)
    }


def report(network: TextProjector, held: HeldOut, means: torch.Tensor) -> dict:
    return {"identification": per_type(identification(network, held, means))}


def train_text_projector(build: "Build") -> None:
    import wandb

    text_views.generate_text_views(build)
    means = torch.from_numpy(
        stored_means(build.whole_mode_index, build.tokens.count())
    ).to(device())
    owners = torch.empty(TEXT_VIEW_COUNT, dtype=torch.long, device=device())
    kinds = torch.empty(TEXT_VIEW_COUNT, dtype=torch.long, device=device())
    targets = torch.empty(
        TEXT_VIEW_COUNT, WEMM_DIM, dtype=torch.float16, device=device()
    )
    sums = torch.zeros(len(VIEW_TYPES), WEMM_DIM, device=device())
    parts = []
    start = 0
    for table in build.text_views.views():
        part = slice(start, start + len(table))
        owners[part], kinds[part], found = views(build, table)
        sums.index_add_(0, kinds[part], found)
        targets[part] = found
        parts.append(part)
        start = part.stop
    mean = sums / torch.bincount(kinds, minlength=len(VIEW_TYPES))[:, None]
    for part in parts:
        targets[part] = residuals(mean, kinds[part], targets[part].float())
    held = evaluated(build, mean)
    weights = training_weights(kinds)
    torch.manual_seed(SEED)
    network = TextProjector().to(device())
    network.standardize(
        means[torch.from_numpy(text_views.training(build)).to(device())]
    )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    average = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(DECAY))

    def inputs(batch: torch.Tensor) -> tuple[torch.Tensor, ...]:
        chosen = kinds[batch]
        vectors = means[owners[batch], network.modalities[chosen]]
        return targets[batch].float(), vectors, chosen

    with wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        job_type="train",
        tags=["text_projector"],
        mode=WANDB_MODE,
        config={
            "batch": BATCH,
            "steps": TRAINING_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "decay": DECAY,
            "seed": SEED,
        },
    ) as run:
        for _ in range(TRAINING_STEPS):
            step(network, average, optimizer, weights, inputs)
        found = {"views": len(owners)} | report(average.module, held, means)
        run.summary.update(found)
        print(json.dumps(found, indent=1), flush=True)
    build.text_projector.save(
        {
            name: value.cpu().numpy()
            for name, value in average.module.state_dict().items()
        }
    )


def stored_projector(store: TextProjectorWeights) -> TextProjector:
    network = TextProjector()
    network.load_state_dict(
        {name: torch.from_numpy(value) for name, value in store.weights().items()}
    )
    return network.to(device()).eval()


def modality_vectors(network: TextProjector, means: torch.Tensor) -> torch.Tensor:
    """Each galaxy's text vector in each AION modality: the mean of its view kinds'
    predictions, galaxies × ``MODALITY_MODES`` × ``WEMM_DIM``."""
    return (
        predicted(network, means)
        .unflatten(0, (len(MODALITY_MODES), len(VIEW_KINDS)))
        .mean(dim=1)
        .transpose(0, 1)
    )
