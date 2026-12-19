from dataclasses import asdict

import numpy as np
import polars as pl
import pytest
import torch

from lgps.config import LGPSModelConfig
from lgps.inference import PROBABILITY_COLUMNS, apply_lgps, predict_lgps_probabilities
from lgps.model import LGPSTransformer, lgps_convert_to_onnx, lgps_convert_to_torchscript
from shared import BALL_FEATURES, BIG_BOOST_COLUMNS, CONTEXT_FEATURES, PLAYER_FEATURES, SMALL_BOOST_COLUMNS


@pytest.fixture
def source(tmp_path):
    columns = {key: [0., 1., 2.] for key in (
        *BALL_FEATURES, *CONTEXT_FEATURES, *BIG_BOOST_COLUMNS, *SMALL_BOOST_COLUMNS)}
    for slot in range(1, 7):
        columns.update({f"player_{slot}_{key}": [0.] * 3 for key in PLAYER_FEATURES})
        columns[f"player_{slot}_team_id"] = [int(slot > 3)] * 3
        columns[f"player_{slot}_on_field"] = [1., 1., float(slot != 6)]
    frame = pl.DataFrame(columns)
    source = tmp_path / "input.parquet"
    frame.write_parquet(source)
    return source


def test_legacy_torchscript(tmp_path, source):
    class LegacyModel(torch.nn.Module):
        def forward(self, ball):
            return ball[:, :3]

    path = tmp_path / "legacy.torchscript.pt"
    torch.jit.trace(LegacyModel(), torch.zeros(2, len(BALL_FEATURES))).save(str(path))
    output, = apply_lgps(source, path, tmp_path / "out", batch_size=2)
    assert pl.read_parquet(output).height == 3
    with pytest.raises(ValueError, match="Re-export"):
        apply_lgps(source, path, tmp_path / "out", entity_masking="players")


@pytest.mark.parametrize("entities", ["all", ("ball", "players", "small_boosts", "context")])
@pytest.mark.parametrize("backend", ["torchscript", "onnx"])
def test_exported_masking(tmp_path, source, entities, backend):
    config = LGPSModelConfig(d_model=32, num_blocks=1, ff_dim=64, model_entities=entities)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        model = LGPSTransformer(config).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(model_config=asdict(config), model_state_dict=model.state_dict()), checkpoint)
    if backend == "torchscript":
        path = lgps_convert_to_torchscript(checkpoint, batch_size=2)
    else:
        path = lgps_convert_to_onnx(checkpoint)

    frame = pl.read_parquet(source)
    rows = np.zeros((3, 44), dtype=bool)
    rows[1, [0, 1, 8, 10, 40, 43]] = True
    rows[2] = True
    for selection, sampled in [(None, False), (["players", "context"], False),
                               (rows, False), ("all", True)]:
        def generator():
            return torch.Generator().manual_seed(42) if sampled else None

        expected = predict_lgps_probabilities(frame, model, entity_masking=selection,
                                              generator=generator())
        masking = (lambda source, frame: rows) if selection is rows else selection
        output, = apply_lgps(source, path, tmp_path / "out", batch_size=2,
                             entity_masking=masking, generator=generator(), threads=2)
        actual = pl.read_parquet(output).select(PROBABILITY_COLUMNS).to_numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
