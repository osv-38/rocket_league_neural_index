from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from shared import DATA_DIR, INPUT_DIR, OptimizerName
from .targets import output_count

OUTPUT_DIR = DATA_DIR / "results" / "lgps"

LGPSOptimizer = OptimizerName
LGPSEntity = Literal["players", "ball", "goals", "big_boosts", "small_boosts", "context", "all"]

@dataclass(frozen=True)
class LGPSModelConfig:
    d_model: int = 128
    num_heads: int = 8
    num_blocks: int = 4
    loops_per_block: int = 1
    ff_dim: int = 256
    expanded_geometry: bool = False
    pairwise_rank: int = 32
    dropout: float = 0.05
    targets_per_team: int = 61
    geometric_width: float = 1.0
    attention_mode: Literal["relational", "standard"] = "relational"
    horizon_seconds: float | None = None
    horizon_max: float = 30.0
    sample_rate: float = 10.0
    model_entities: LGPSEntity = "all"
    # Train goal-only outputs: blue and orange scoring buckets, with no
    # neither class or output bucket.
    two_way_prediction: bool = False
    readout: Literal["pool", "ball"] = "pool"

    @property
    def num_outputs(self) -> int:
        return output_count(
            self.targets_per_team, self.horizon_seconds, self.two_way_prediction,
        )

@dataclass(frozen=True)
class LGPSTrainConfig:
    input_path: Path = INPUT_DIR
    test_path: Path | None = None
    batch_size: int = 8192
    validation_batch_size: int = 8192
    effective_batch_size: int = 65536
    epochs: int = 10
    optimizer: LGPSOptimizer = "Hybrid"
    learning_rate: float = 3e-4
    muon_learning_rate: float = 2e-2
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-2
    gradient_clip_norm: float = 1.0
    seed: int = 42
    activation_checkpointing: bool = False
    block_compilation: bool = False
    train_split: float = 0.95
    val_split: float = 0.05
    log_interval: int = 100
    gradnorm_alpha: float = 1.5
    gradnorm_momentum: float = 0.9
    aux_tasks: tuple[object, ...] | list[object] | None = None
    # Remove rows from stints that finish without either team scoring.
    drop_neither: bool = False
    # Rotate the field 180 degrees for half of training frames.
    random_augmentation: bool = True
    # Independently swap team identities with probability 0.5 per training frame.
    random_team_switching: bool = True
    store_model_checkpoint: bool = False
    entity_masking: LGPSEntity = "all"

@dataclass(frozen=True)
class LGPSRuntimeConfig:
    device: str = "cuda"
    world_size: int = 2
    ddp_backend: Literal["nccl", "gloo", "mpi", "ucc", "xccl"] = "nccl"
    find_unused_parameters: bool = False
    amp_policy: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    data_workers: int = 2
    prefetch_factor: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_mode: Literal["online", "offline", "disabled", "shared"] | None = None

DEFAULT_MODEL_CONFIG = LGPSModelConfig(
    d_model=128,
    num_heads=8,
    num_blocks=8,
    loops_per_block=1,
    ff_dim=256,
    expanded_geometry=True,
    pairwise_rank=32,
    dropout=0.05,
    readout="ball",
    two_way_prediction=False,
    targets_per_team=10,
    geometric_width=1.5,
    horizon_seconds=10.0,
    horizon_max=10.0,
    sample_rate=10.0,
    model_entities=["players", "ball", "goals", "big_boosts", "context"]
)

DEFAULT_TRAIN_CONFIG = LGPSTrainConfig(
    input_path=INPUT_DIR,
    optimizer="Hybrid",
    activation_checkpointing=False,
    block_compilation=True,
    drop_neither=False,
    random_augmentation=True,
    random_team_switching=True,
    entity_masking=["players", "context"],
    batch_size=8192,
    validation_batch_size=92672,
    effective_batch_size=65536,
    epochs=24,
    learning_rate=0.0003,
    min_learning_rate=0.000001,
    weight_decay=0.01,
    gradient_clip_norm=1.0,
    train_split=0.95,
    val_split=0.05,
    log_interval=100,
    aux_tasks=None,
    store_model_checkpoint=True
)

DEFAULT_RUNTIME_CONFIG = LGPSRuntimeConfig(
    device="cuda",
    world_size=2,
    ddp_backend="nccl",
    find_unused_parameters=False,
    amp_policy="auto",
    data_workers=2,
    prefetch_factor=2,
    pin_memory=True,
    persistent_workers=True,
    compile_mode=None,
    wandb_project="latent-goal-probability-state",
    wandb_entity="project-signal",
    wandb_run_name="LGPSTransformer",
    wandb_mode="online"
)
