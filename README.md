# Rocket League Neural Index

### Fine-Grained Evaluation of Human Gameplay Behaviours in Rocket League

Training Data: 
Rocket League replays collected from the following seasons and parsed with the [AnalyzeRL Boxcars library](https://pypi.org/project/analyzerl-boxcars):
- Season X
- 2021-22
- 2022-23
- 2024
- 2025

Replay Files were collected from the following sources:
- https://www.kaggle.com/datasets/dster/rocket-league-rlcs-season-x-replays
- https://www.kaggle.com/datasets/dster/rocket-league-rlcs-season-2021-22-replays
- https://www.kaggle.com/datasets/dster/rocket-league-rlcs-season-2022-23-replays
- https://www.kaggle.com/datasets/dster/rocket-league-rlcs-season-2024-replays
- https://www.kaggle.com/datasets/dster/rocket-league-rlcs-season-2025-replays

## [Latent Goal-Probability State](https://www.kaggle.com/models/owensingh38/latent-goal-probability-state)

### Estimating the latent quantification of the current momentum of Rocket League matches by frame.

Given high-resolution information on the position of a Rocket  League replay frame in play that occurs in between goals, how accurately can we identify its "latent goal-probability state"; that is, the underlying probabilities of one or neither team scoring within some period of time that describe the current "momentum" of the game.

Outputs from replay parsing yield data in 30 frames per second, or 30hz.  For each replay in these seasons, the full replay frames dataset is first downsampled into 10hz (hinged on the frames directly before a goal is scored) and then is reduced into mid-play frame states only.

### Architecture

```text
LGPSTransformer(
  (ball_stream): LGPSAgent(
    (network): Sequential(
      (0): Linear(in_features=13, out_features=128, bias=True)
      (1): GELU(approximate='none')
      (2): Linear(in_features=128, out_features=128, bias=True)
      (3): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    )
  )
  (player_stream): LGPSAgent(
    (network): Sequential(
      (0): Linear(in_features=92, out_features=128, bias=True)
      (1): GELU(approximate='none')
      (2): Linear(in_features=128, out_features=128, bias=True)
      (3): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    )
  )
  (goal_stream): LGPSAgent(
    (network): Sequential(
      (0): Linear(in_features=9, out_features=128, bias=True)
      (1): GELU(approximate='none')
      (2): Linear(in_features=128, out_features=128, bias=True)
      (3): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    )
  )
  (big_boost_stream): LGPSAgent(
    (network): Sequential(
      (0): Linear(in_features=7, out_features=128, bias=True)
      (1): GELU(approximate='none')
      (2): Linear(in_features=128, out_features=128, bias=True)
      (3): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    )
  )
  (context_token): LGPSAgent(
    (network): Sequential(
      (0): Linear(in_features=5, out_features=128, bias=True)
      (1): GELU(approximate='none')
      (2): Linear(in_features=128, out_features=128, bias=True)
      (3): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    )
  )
  (type_embedding): Embedding(4, 128)
  (team_embedding): Embedding(3, 128)
  (geometry): RelationalGeometry()
  (blocks): ModuleList(
    (0-7): 8 x LGPSTransformerBlock(
      (norm1): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
      (attention): LGPSAttention(
        (q): Linear(in_features=128, out_features=128, bias=True)
        (k): Linear(in_features=128, out_features=128, bias=True)
        (v): Linear(in_features=128, out_features=128, bias=True)
        (out): Linear(in_features=128, out_features=128, bias=True)
        (geometry_bias): Sequential(
          (0): Linear(in_features=156, out_features=128, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=128, out_features=8, bias=True)
        )
        (pairwise_source): Linear(in_features=128, out_features=256, bias=True)
        (pairwise_target): Linear(in_features=128, out_features=256, bias=True)
        (pairwise_source_role): Linear(in_features=13, out_features=8, bias=True)
        (pairwise_target_role): Linear(in_features=13, out_features=8, bias=True)
        (pad_geometry_bias): Sequential(
          (0): Linear(in_features=3, out_features=128, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=128, out_features=8, bias=True)
        )
        (dropout): Dropout(p=0.05, inplace=False)
      )
      (norm2): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
      (ffn): Sequential(
        (0): Linear(in_features=128, out_features=256, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.05, inplace=False)
        (3): Linear(in_features=256, out_features=128, bias=True)
        (4): Dropout(p=0.05, inplace=False)
      )
    )
  )
  (pool): LearnedQueryPooling(
    (norm): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    (attention): MultiheadAttention(
      (out_proj): NonDynamicallyQuantizableLinear(in_features=128, out_features=128, bias=True)
    )
  )
  (head): Sequential(
    (0): LayerNorm((256,), eps=1e-05, elementwise_affine=True)
    (1): Linear(in_features=256, out_features=128, bias=True)
    (2): GELU(approximate='none')
    (3): Dropout(p=0.05, inplace=False)
    (4): Linear(in_features=128, out_features=21, bias=True)
  )
  (ball_state_aux): LGPSBallStateAux(
    (feedback_projection): Linear(in_features=13, out_features=128, bias=False)
    (heads): ModuleDict(
      (1): Sequential(
        (0): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
        (1): Linear(in_features=128, out_features=128, bias=True)
        (2): GELU(approximate='none')
        (3): Linear(in_features=128, out_features=13, bias=True)
      )
      (5): Sequential(
        (0): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
        (1): Linear(in_features=128, out_features=128, bias=True)
        (2): GELU(approximate='none')
        (3): Linear(in_features=128, out_features=13, bias=True)
      )
      (10): Sequential(
        (0): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
        (1): Linear(in_features=128, out_features=128, bias=True)
        (2): GELU(approximate='none')
        (3): Linear(in_features=128, out_features=13, bias=True)
      )
      (20): Sequential(
        (0): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
        (1): Linear(in_features=128, out_features=128, bias=True)
        (2): GELU(approximate='none')
        (3): Linear(in_features=128, out_features=13, bias=True)
      )
    )
  )
  (next_touch_aux): LGPSNextTouchAux(
    (player_score): Linear(in_features=128, out_features=1, bias=True)
    (global_score): Linear(in_features=128, out_features=128, bias=True)
    (player_time): Linear(in_features=128, out_features=1, bias=True)
  )
  (mask_embedding): Embedding(5, 128)
  (mask_norm): LayerNorm((128,), eps=1e-05, elementwise_affine=False)
)
```

### Results 

Model Metrics, Epoch 10 Validation
- Log Loss (Collapsed, Three-Way): 0.343071
- Brier Score (Collapsed, Three-Way): 0.169470
- Macro ROC-AUC: 0.760736
- Macro PR-AUC: 0.555550

![LGPS Calibration](results/lgps/lgps_calibration.png)
![LGPS ROC-AUC](results/lgps/lgps_roc_auc.png)
![LGPS PR-AUC](results/lgps/lgps_pr_auc.png)
![LGPS Probability Distribution](results/lgps/lgps_probability_distribution.png)

### Example Inference

```python
from analyzerl_boxcars import parse_replay

REPLAY = "data/frames/game.replay"
CHECKPOINT = "data/models/lgps/lgps_transformer.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

frames = parse_replay(REPLAY, event_tagging=False)

checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)

model_config = LGPSModelConfig(**checkpoint["model_config"])
model = create_model(model_config, train_config).to(device).eval(); 

model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in 
checkpoint["model_state_dict"].items()})

batch = {key: value.to(device) for key, value in 
EntityTokenizer(model_entities=model_config.model_entities)(frames).items()}

with torch.inference_mode():
    logits = model(batch["ball"], batch["players"], batch["goals"], batch["entity_types"], batch["entity_teams"], batch["game_context"], batch.get("big_boosts"), batch.get("small_boosts"))

probabilities = collapse_probabilities(logits.softmax(-1), model_config.targets_per_team).cpu().numpy()
```

### LGPS Architectural Summary

![LGPS Architectural Summary](visualizations/lgps/lgps_architectural_summary_418EC78F4B71E4962A5B7594CDE40728_5645.png)

## RLNI Calculation

The LGPS model is trained with uniformly sampled masking (per-entity), replacing observed entities with a special learned embedding and prepping the model with the ability to infer valid probabilities with missing information.  To calculate the final metric, abbreviated as RLNI, a set of coalitions is generated, ranging from a frame state in which all players are masked to the observed frame state in which no players are masked.  Using the frame state with all players masked as the baseline, average marginal contributions are computed per player, weighted by the number of unmasked players in each coalition.  These are also known as [Shapley values](https://en.wikipedia.org/wiki/Shapley_value).

## License
Apache License 2.0. See [LICENSE](LICENSE).
