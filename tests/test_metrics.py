import numpy as np
import pandas as pd

from risk_portfolio_engine import EngineConfig, RiskPortfolioEngine
from risk_portfolio_engine.engine import CONFIG_YAML


def test_max_drawdown_negative_or_zero():
    engine = RiskPortfolioEngine(EngineConfig.from_yaml(CONFIG_YAML))
    r = pd.Series([0.01, -0.02, 0.005, -0.01, 0.02])
    mdd, dd, equity = engine.max_drawdown(r)
    assert mdd <= 0
    assert len(dd) == len(r)
    assert len(equity) == len(r)


def test_regularized_cov_symmetric():
    cov = np.array([[1.0, 0.2], [0.2, 1.0]])
    out = RiskPortfolioEngine.regularized_cov(cov)
    assert np.allclose(out, out.T)
