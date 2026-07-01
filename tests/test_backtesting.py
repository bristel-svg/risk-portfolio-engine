import numpy as np

from risk_portfolio_engine import EngineConfig, RiskPortfolioEngine
from risk_portfolio_engine.engine import CONFIG_YAML


def make_engine():
    return RiskPortfolioEngine(EngineConfig.from_yaml(CONFIG_YAML))


def test_kupiec_valid_output():
    engine = make_engine()
    lr, pvalue = engine.kupiec_test(x=10, N=1000, p=0.01)
    assert lr >= 0
    assert 0 <= pvalue <= 1


def test_christoffersen_counts():
    engine = make_engine()
    exceptions = np.array([0, 0, 1, 0, 1, 1, 0, 0], dtype=int)
    lr, pvalue, n00, n01, n10, n11 = engine.christoffersen_independence_test(exceptions)
    assert n00 + n01 + n10 + n11 == len(exceptions) - 1
    assert lr >= 0
    assert 0 <= pvalue <= 1


def test_basel_traffic_light_values():
    engine = make_engine()
    assert engine.basel_traffic_light(10, 1000, 0.01) in {"Verde", "Amarillo", "Rojo"}
