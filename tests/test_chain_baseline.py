"""Check chain grouping, chronological predecessors and padding isolation."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from flight_delay.models.chain_baseline import AeolusChainLSTM, SGDANFlightNumber


def test_predecessors_stay_in_carrier_number_day_group():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_chain_baseline.py"
    spec = importlib.util.spec_from_file_location("prepare_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    carriers = np.array([0, 0, 0, 1, 0])
    numbers = np.array([1, 1, 1, 1, 2])
    dates = np.array([1, 1, 2, 1, 1])
    times = np.array([30, 10, 20, 25, 35])
    indices, lengths = module.predecessor_indices(carriers, numbers, dates, times, length=3)
    np.testing.assert_array_equal(indices[0], [1, 0, -1])
    np.testing.assert_array_equal(lengths, [2, 1, 1, 1, 1])
    for row, length in enumerate(lengths):
        previous = indices[row, :length]
        assert previous[-1] == row
        assert (carriers[previous] == carriers[row]).all()
        assert (numbers[previous] == numbers[row]).all()
        assert (dates[previous] == dates[row]).all()
        assert (times[previous] <= times[row]).all()


def test_neighbors_share_airport_hour_and_precede_query():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_sgdan_neighbors.py"
    spec = importlib.util.spec_from_file_location("prepare_neighbors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    airports = np.array([0, 0, 1, 0, 0])
    times = np.array([30, 10, 20, 65, 35])
    neighbors = module.airport_neighbors(airports, times, width=3)
    np.testing.assert_array_equal(neighbors[4], [4, 0, 1])
    for row in range(len(times)):
        previous = neighbors[row][neighbors[row] >= 0]
        assert (airports[previous] == airports[row]).all()
        assert (times[previous] // 60 == times[row] // 60).all()
        assert (times[previous] <= times[row]).all()


@pytest.mark.parametrize("constructor", [AeolusChainLSTM, SGDANFlightNumber])
def test_chain_model_ignores_padding_and_labels(constructor):
    torch.manual_seed(42)
    model = constructor(2, 3).eval()
    batch = dict(chain_num=torch.randn(2, 6, 10),
                 chain_carrier=torch.zeros(2, 6, dtype=torch.long),
                 chain_origin=torch.zeros(2, 6, dtype=torch.long),
                 chain_dest=torch.ones(2, 6, dtype=torch.long),
                 chain_length=torch.tensor([1, 3]), target=torch.zeros(2))
    if constructor is SGDANFlightNumber:
        batch.update(neighbor_num=torch.randn(2, 6, 2, 3, 10),
                     neighbor_carrier=torch.zeros(2, 6, 2, 3, dtype=torch.long),
                     neighbor_origin=torch.zeros(2, 6, 2, 3, dtype=torch.long),
                     neighbor_dest=torch.ones(2, 6, 2, 3, dtype=torch.long),
                     neighbor_valid=torch.ones(2, 6, 2, 3, dtype=torch.bool))
        batch["neighbor_valid"][..., -1] = False
    predicted = model(batch)
    changed = {key: value.clone() for key, value in batch.items()}
    changed["chain_num"][0, 1:] = 999
    changed["chain_num"][1, 3:] = -999
    changed["target"][:] = 99999
    if constructor is SGDANFlightNumber:
        changed["neighbor_num"][..., -1, :] = 99999
    torch.testing.assert_close(predicted, model(changed))
    assert predicted.shape == (2,) and torch.isfinite(predicted).all()
    predicted.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
