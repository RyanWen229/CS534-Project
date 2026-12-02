"""Check flight-level adapter ordering, label isolation and learnable gradients."""
from pathlib import Path

import numpy as np
import pytest
import torch

from flight_delay.config import ModelConfig
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.models.paper_baselines import PaperAirportLSTM, PaperSTPN


@pytest.mark.parametrize("name", ["lstm", "dst_gat", "stpn"])
def test_flight_adapter_contract(name):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    graph = DualGraphBundle(
        apt_edge_index=np.array([[0, 1], [1, 0]]),
        apt_edge_attr=np.ones((2, 3), dtype=np.float32),
        flow_edge_index=np.empty((2, 0), dtype=np.int64),
        flow_edge_attr=np.empty((0, 3), dtype=np.float32),
        cell_carrier_ids=np.array([0, 1, 0]), cell_airport_ids=np.array([0, 0, 1]),
        cell_log_volume=np.ones(3, dtype=np.float32),
        flat_same_apt_edges=np.empty((2, 0), dtype=np.int64),
        flat_same_air_edges=np.empty((2, 0), dtype=np.int64),
        num_carriers=2, num_airports=2, num_cells=3)
    cfg = ModelConfig()
    if name == "stpn":
        source = Path("data/external_sources/stpn_model.py")
        if not source.exists():
            pytest.skip("Run run_paper_baselines.py --fetch-stpn to check author backbone")
        model = PaperSTPN(graph, 12, 10, cfg, source)
    else:
        model = PaperAirportLSTM(graph, 12, 10, cfg, use_gat=name == "dst_gat")
    batch = dict(cell_seq=torch.randn(2, 3, 6, 12),
                 flight_snap=torch.tensor([0, 1, 0]), flight_origin=torch.tensor([0, 1, 1]),
                 flight_dest=torch.tensor([1, 0, 0]), flight_carrier=torch.tensor([0, 1, 0]),
                 flight_num=torch.randn(3, 10), target=torch.randn(3))
    model.eval()
    result = model(batch)
    assert result.shape == (3,)
    assert torch.isfinite(result).all()
    changed = dict(batch, target=torch.full((3,), 99999.0))
    torch.testing.assert_close(result, model(changed))
    order = torch.tensor([2, 0, 1])
    reordered = {key: value if key == "cell_seq" else value[order] for key, value in batch.items()}
    torch.testing.assert_close(model(reordered), result[order])
    result.square().mean().backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in grads)
