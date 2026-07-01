import numpy as np

from risk_portfolio_engine import EngineConfig, RiskPortfolioEngine
from risk_portfolio_engine.engine import CONFIG_YAML


def test_config_weights_sum_to_one():
    cfg = EngineConfig.from_yaml(CONFIG_YAML)
    assert np.isclose(sum(cfg.weights.values()), 1.0)


def test_engine_initializes():
    cfg = EngineConfig.from_yaml(CONFIG_YAML)
    engine = RiskPortfolioEngine(cfg)
    assert list(engine.weights.index) == cfg.assets
    assert np.isclose(engine.weights.sum(), 1.0)
