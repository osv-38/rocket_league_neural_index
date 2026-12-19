import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rlni import RocketLeagueNeuralIndex


@pytest.fixture
def scorer(monkeypatch):
    # Isolate replay ordering and alignment from model inference.
    scorer = RocketLeagueNeuralIndex.__new__(RocketLeagueNeuralIndex)
    scorer.model = object()
    scorer.threads = None

    def prepare(frame):
        assert frame['frame_number'].cast(pl.Int64).is_sorted()
        return frame.filter(pl.col('active')), 10

    def score_roster(frame, segment, rate):
        return frame.select(
            pl.col('frame_number').cast(pl.Int64),
            pl.col('value').alias('latent_blue_goal_probability'),
            pl.lit(segment).alias('rlni_segment'),
        ), segment + 1

    monkeypatch.setattr(scorer, '_read_replay', prepare)
    monkeypatch.setattr(scorer, '_score_roster', score_roster)
    return scorer


def test_replays_sorted_before_preparation_and_aligned_by_frame(scorer):
    raw = pl.DataFrame({
        'replay_id': ['b', 'a', 'b', 'b', 'a'],
        'frame_number': ['10', '10', '2', '5', '2'],
        'player_1_id': ['new', 'a', 'old', 'old', 'a'],
        'active': [True, True, True, False, True],
        'value': [1, 2, 3, 4, 5],
    })
    result = scorer.score(raw)
    assert_frame_equal(result.select(raw.columns), raw[[2, 3, 0, 4, 1]])
    assert result['latent_blue_goal_probability'].to_list() == [3, None, 1, 5, 2]
    assert result['rlni_segment'].to_list() == [0, None, 1, 0, 0]
    assert_frame_equal(scorer.calculate(result), result)


@pytest.mark.parametrize('numbers', [[1, 1], [1, None]])
def test_invalid_frame_numbers_rejected_before_inference(scorer, numbers):
    with pytest.raises(ValueError, match='unique, non-null'):
        scorer.score(pl.DataFrame({'frame_number': numbers}))


def test_context_always_masked(scorer, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import rlni.calculate_rlni as calc

    scorer.model = SimpleNamespace(config=SimpleNamespace(targets_per_team=1, two_way_prediction=False))
    scorer.device, scorer.precision, scorer.horizon = 'cpu', 'fp32', 10
    scorer.lgps_batch_size = 2
    masks = []

    def capture(model, feed, start, end, precision):
        masks.extend(feed['entity_mask'].tolist())
        return np.zeros((end, 3))

    monkeypatch.setattr(calc, '_native_lgps_logits', capture)
    monkeypatch.setattr(calc, '_probabilities', lambda logits, *args: logits)
    scorer._predict({}, np.arange(3), [0, 1], np.array([0, 1, 3]))
    assert all(mask[43] for mask in masks)
    assert [mask[1:3] for mask in masks] == [[True, True], [False, True], [False, False]]
    assert sum(masks[-1]) == 1
