# -*- coding: utf-8 -*-


from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import datetime as dt
import json
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import minimize
from scipy.stats import norm, chi2, t as student_t, genpareto, binom

try:
    import yaml
    YAML_AVAILABLE = True
except Exception:
    YAML_AVAILABLE = False

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except Exception:
    yf = None
    YFINANCE_AVAILABLE = False

try:
    from sklearn.covariance import LedoitWolf
    SKLEARN_AVAILABLE = True
except Exception:
    LedoitWolf = None
    SKLEARN_AVAILABLE = False

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except Exception:
    cp = None
    CVXPY_AVAILABLE = False

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except Exception:
    arch_model = None
    ARCH_AVAILABLE = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except Exception:
    go = None
    make_subplots = None
    PLOTLY_AVAILABLE = False


CONFIG_YAML = """
project_name: Motor Institucional de Riesgo de Mercado y Optimización
assets: [SPY, AAPL, TLT, IEF, LQD, AGG]
weights:
  SPY: 0.35
  AAPL: 0.15
  TLT: 0.15
  IEF: 0.15
  LQD: 0.10
  AGG: 0.10
asset_classes:
  SPY: Equity
  AAPL: Equity
  TLT: Fixed Income
  IEF: Fixed Income
  LQD: Credit
  AGG: Fixed Income
asset_bounds:
  SPY: [0.00, 0.45]
  AAPL: [0.00, 0.20]
  TLT: [0.00, 0.30]
  IEF: [0.00, 0.35]
  LQD: [0.00, 0.25]
  AGG: [0.00, 0.35]
class_bounds:
  Equity: [0.25, 0.70]
  Fixed Income: [0.20, 0.70]
  Credit: [0.00, 0.25]
initial_investment: 1000000
confidence_level: 0.99
trading_days: 252
history_years: 5
risk_free_rate: 0.04
lookback_window: 252
ewma_lambda: 0.94
mc_simulations: 50000
seed: 42
transaction_cost_bps: 5
walk_forward:
  enabled: true
  lookback_days: 504
  rebalance_step_days: 21
  max_periods: 60
  strategies: [Actual, MinVar, MaxSharpe, RiskParity, MaxDiversification, CVaR]
garch:
  enabled: true
  lookback_days: 504
  refit_every: 1
  max_forecasts: 750
cvar:
  target_return_mode: current
  target_return_floor: risk_free
  mean_cvar_tradeoff: 4.0
  ridge_penalty: 0.000001
black_litterman:
  tau: 0.05
  risk_aversion: 2.5
  views:
    - name: SPY retorno anual esperado 7%
      weights: {SPY: 1.0}
      value: 0.07
      confidence: 0.55
    - name: AAPL supera a SPY en 2% anual
      weights: {AAPL: 1.0, SPY: -1.0}
      value: 0.02
      confidence: 0.50
output_dir: resultados_motor_institucional
"""


@dataclass
class EngineConfig:
    project_name: str
    assets: List[str]
    weights: Dict[str, float]
    asset_classes: Dict[str, str]
    asset_bounds: Dict[str, Tuple[float, float]]
    class_bounds: Dict[str, Tuple[float, float]]
    initial_investment: float = 1_000_000.0
    confidence_level: float = 0.99
    trading_days: int = 252
    history_years: int = 5
    risk_free_rate: float = 0.04
    lookback_window: int = 252
    ewma_lambda: float = 0.94
    mc_simulations: int = 50_000
    seed: int = 42
    transaction_cost_bps: float = 5.0
    walk_forward: Dict[str, Any] = field(default_factory=dict)
    garch: Dict[str, Any] = field(default_factory=dict)
    black_litterman: Dict[str, Any] = field(default_factory=dict)
    cvar: Dict[str, Any] = field(default_factory=dict)
    output_dir: str = "resultados_motor_institucional"

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "EngineConfig":
        if YAML_AVAILABLE:
            data = yaml.safe_load(yaml_text)
        else:
            raise ImportError("PyYAML no está disponible. En Colab instala PyYAML.")
        cfg = cls(
            project_name=data["project_name"],
            assets=list(data["assets"]),
            weights={k: float(v) for k, v in data["weights"].items()},
            asset_classes=dict(data["asset_classes"]),
            asset_bounds={k: tuple(map(float, v)) for k, v in data["asset_bounds"].items()},
            class_bounds={k: tuple(map(float, v)) for k, v in data["class_bounds"].items()},
            initial_investment=float(data.get("initial_investment", 1_000_000)),
            confidence_level=float(data.get("confidence_level", 0.99)),
            trading_days=int(data.get("trading_days", 252)),
            history_years=int(data.get("history_years", 5)),
            risk_free_rate=float(data.get("risk_free_rate", 0.04)),
            lookback_window=int(data.get("lookback_window", 252)),
            ewma_lambda=float(data.get("ewma_lambda", 0.94)),
            mc_simulations=int(data.get("mc_simulations", 50_000)),
            seed=int(data.get("seed", 42)),
            transaction_cost_bps=float(data.get("transaction_cost_bps", 5)),
            walk_forward=dict(data.get("walk_forward", {})),
            garch=dict(data.get("garch", {})),
            black_litterman=dict(data.get("black_litterman", {})),
            cvar=dict(data.get("cvar", {})),
            output_dir=str(data.get("output_dir", "resultados_motor_institucional")),
        )
        cfg._raw_yaml = yaml_text
        return cfg


class RiskPortfolioEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.assets = cfg.assets
        self.rng = np.random.default_rng(cfg.seed)
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.weights = pd.Series(cfg.weights, dtype=float).reindex(self.assets)
        self.alpha = 1.0 - cfg.confidence_level
        self.prices: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.portfolio_returns: Optional[pd.Series] = None
        self.results: Dict[str, Any] = {}
        self.optimization_log: List[Dict[str, Any]] = []
        self.validate_config()

    # ------------------------------------------------------------------
    # Validación y datos
    # ------------------------------------------------------------------
    def validate_config(self) -> None:
        if self.weights.isna().any():
            raise ValueError("Faltan pesos para algunos activos del config.")
        if not np.isclose(self.weights.sum(), 1.0, atol=1e-10):
            raise ValueError(f"Los pesos deben sumar 1. Suma actual: {self.weights.sum():.8f}")
        missing_classes = [a for a in self.assets if a not in self.cfg.asset_classes]
        if missing_classes:
            raise ValueError(f"Faltan clases de activo para: {missing_classes}")
        missing_bounds = [a for a in self.assets if a not in self.cfg.asset_bounds]
        if missing_bounds:
            raise ValueError(f"Faltan límites por activo para: {missing_bounds}")
        for a in self.assets:
            lb, ub = self.cfg.asset_bounds[a]
            if lb < 0 or ub > 1 or lb > ub:
                raise ValueError(f"Bounds inválidos para {a}: {(lb, ub)}")

    def download_prices(self) -> pd.DataFrame:
        if not YFINANCE_AVAILABLE:
            raise ImportError("yfinance no está disponible. En Colab instala yfinance.")
        end_date = dt.date.today()
        start_date = end_date - dt.timedelta(days=int(self.cfg.history_years * 365.25))
        print(f"Descargando datos ajustados desde {start_date} hasta {end_date}...")
        raw = yf.download(
            self.assets,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            group_by="column",
        )
        if raw.empty:
            raise RuntimeError("yfinance no devolvió datos. Revisa tickers, fechas o conexión.")
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            prices = raw[["Close"]].copy()
            prices.columns = self.assets
        missing = [a for a in self.assets if a not in prices.columns]
        if missing:
            raise RuntimeError(f"Faltan activos en la descarga: {missing}")
        prices = prices[self.assets].ffill().dropna(how="any")
        if len(prices) < self.cfg.lookback_window + 30:
            raise RuntimeError("Muy pocos datos para backtesting rolling.")
        self.prices = prices
        self.results["data_quality"] = pd.DataFrame({
            "Nulos": prices.isna().sum(),
            "Precio inicial": prices.iloc[0],
            "Precio final": prices.iloc[-1],
            "Retorno simple total": prices.iloc[-1] / prices.iloc[0] - 1,
        })
        return prices

    def compute_returns(self) -> pd.DataFrame:
        if self.prices is None:
            raise RuntimeError("Primero ejecuta download_prices().")
        returns = self.prices[self.assets].pct_change().dropna()
        returns = returns[self.assets]
        portfolio_returns = returns.dot(self.weights)
        self.returns = returns
        self.portfolio_returns = portfolio_returns
        return returns

    # ------------------------------------------------------------------
    # Métricas base
    # ------------------------------------------------------------------
    def max_drawdown(self, r: pd.Series) -> Tuple[float, pd.Series, pd.Series]:
        equity = (1.0 + r).cumprod()
        peak = equity.cummax()
        dd = equity / peak - 1.0
        return float(dd.min()), dd, equity

    def performance_metrics(self, r: Optional[pd.Series] = None) -> pd.Series:
        r = self.portfolio_returns if r is None else r
        if r is None:
            raise RuntimeError("No hay retornos calculados.")
        n = len(r)
        equity = (1.0 + r).cumprod()
        ann_return_compound = equity.iloc[-1] ** (self.cfg.trading_days / n) - 1.0
        ann_return_mean = r.mean() * self.cfg.trading_days
        ann_vol = r.std(ddof=1) * np.sqrt(self.cfg.trading_days)
        downside = r[r < 0]
        downside_vol = downside.std(ddof=1) * np.sqrt(self.cfg.trading_days) if len(downside) > 1 else np.nan
        sharpe = (ann_return_compound - self.cfg.risk_free_rate) / ann_vol if ann_vol > 0 else np.nan
        sortino = (ann_return_compound - self.cfg.risk_free_rate) / downside_vol if downside_vol and downside_vol > 0 else np.nan
        mdd, _, _ = self.max_drawdown(r)
        calmar = ann_return_compound / abs(mdd) if mdd < 0 else np.nan
        return pd.Series({
            "Retorno anualizado compuesto": ann_return_compound,
            "Retorno anualizado media diaria": ann_return_mean,
            "Volatilidad anualizada": ann_vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Máximo drawdown": mdd,
            "Calmar": calmar,
            "Retorno diario medio": r.mean(),
            "Volatilidad diaria": r.std(ddof=1),
            "N días": n,
        })

    # ------------------------------------------------------------------
    # VaR / ES estático
    # ------------------------------------------------------------------
    def var_es_static(self) -> pd.DataFrame:
        if self.portfolio_returns is None or self.returns is None:
            raise RuntimeError("Calcula retornos primero.")
        r = self.portfolio_returns
        inv = self.cfg.initial_investment
        alpha = self.alpha
        cl = self.cfg.confidence_level
        rows = []

        q_hist = float(np.quantile(r, alpha))
        es_hist = float(-r[r <= q_hist].mean())
        rows.append(["Histórico", q_hist, -q_hist, es_hist])

        mu, sigma = float(r.mean()), float(r.std(ddof=1))
        z = norm.ppf(alpha)
        q_norm = mu + z * sigma
        es_norm = -mu + sigma * norm.pdf(z) / alpha
        rows.append(["Paramétrico normal", q_norm, -q_norm, es_norm])

        # Monte Carlo normal multivariado
        mu_vec = self.returns.mean().values
        cov = self.regularized_cov(self.returns.cov().values)
        sim_norm = self.rng.multivariate_normal(mu_vec, cov, size=self.cfg.mc_simulations)
        sim_port = sim_norm @ self.weights.values
        q_mc = float(np.quantile(sim_port, alpha))
        rows.append(["Monte Carlo normal", q_mc, -q_mc, np.nan])

        # Monte Carlo t-student multivariado simple: escala por chi-cuadrado para colas pesadas.
        df = 5
        z_norm = self.rng.multivariate_normal(np.zeros(len(self.assets)), cov, size=self.cfg.mc_simulations)
        chi = self.rng.chisquare(df, size=self.cfg.mc_simulations)
        sim_t = mu_vec + z_norm * np.sqrt(df / chi)[:, None]
        sim_t_port = sim_t @ self.weights.values
        q_mct = float(np.quantile(sim_t_port, alpha))
        rows.append(["Monte Carlo t-Student", q_mct, -q_mct, np.nan])

        # EVT POT sobre pérdidas positivas.
        evt = self.evt_var_es(r, confidence=cl, threshold_quantile=0.95)
        rows.append(["EVT POT-GPD", -evt["VaR perdida %"], evt["VaR perdida %"], evt["ES perdida %"]])

        out = pd.DataFrame(rows, columns=["Modelo", "Umbral retorno", "VaR pérdida %", "Expected Shortfall %"])
        out["VaR USD"] = out["VaR pérdida %"] * inv
        out["Expected Shortfall USD"] = out["Expected Shortfall %"] * inv
        self.results["var_es_static"] = out
        return out

    def evt_var_es(self, returns: pd.Series, confidence: float, threshold_quantile: float = 0.95) -> Dict[str, float]:
        losses = -returns.dropna()
        u = float(np.quantile(losses, threshold_quantile))
        exceedances = losses[losses > u] - u
        n = len(losses)
        nu = len(exceedances)
        if nu < 20:
            return {"threshold": u, "shape_xi": np.nan, "scale_beta": np.nan, "VaR perdida %": np.nan, "ES perdida %": np.nan, "n_exceedances": nu}
        # Floc=0 porque modelamos excesos positivos sobre el umbral.
        xi, loc, beta = genpareto.fit(exceedances.values, floc=0)
        tail_prob = 1.0 - confidence
        # POT: P(L > x) = (Nu/N) * (1 + xi*(x-u)/beta)^(-1/xi)
        if abs(xi) < 1e-8:
            var_loss = u + beta * np.log((nu / n) / tail_prob)
        else:
            var_loss = u + (beta / xi) * (((nu / n) / tail_prob) ** xi - 1.0)
        if xi < 1:
            es_loss = (var_loss + beta - xi * u) / (1.0 - xi)
        else:
            es_loss = np.nan
        return {
            "threshold": u,
            "shape_xi": float(xi),
            "scale_beta": float(beta),
            "VaR perdida %": float(max(0.0, var_loss)),
            "ES perdida %": float(max(0.0, es_loss)) if not np.isnan(es_loss) else np.nan,
            "n_exceedances": int(nu),
        }

    # ------------------------------------------------------------------
    # Rolling VaR / ES y backtesting
    # ------------------------------------------------------------------
    def rolling_var_es(self) -> pd.DataFrame:
        if self.portfolio_returns is None:
            raise RuntimeError("Calcula retornos primero.")
        r = self.portfolio_returns.dropna()
        w = self.cfg.lookback_window
        alpha = self.alpha
        z = norm.ppf(alpha)
        rows = []
        ewma_sigma_prev = None

        for i in range(w, len(r)):
            train = r.iloc[i - w:i]
            actual = r.iloc[i]
            date = r.index[i]

            # Histórico
            var_hist = float(np.quantile(train, alpha))
            es_hist = float(-train[train <= var_hist].mean()) if (train <= var_hist).any() else np.nan

            # Paramétrico normal
            mu = float(train.mean())
            sigma = float(train.std(ddof=1))
            var_norm = mu + z * sigma
            es_norm = -mu + sigma * norm.pdf(z) / alpha

            # EWMA RiskMetrics
            sigma_ewma = self.ewma_volatility(train, self.cfg.ewma_lambda)
            var_ewma = mu + z * sigma_ewma
            es_ewma = -mu + sigma_ewma * norm.pdf(z) / alpha
            ewma_sigma_prev = sigma_ewma

            rows.append({
                "Fecha": date,
                "Retorno real": actual,
                "VaR historico": var_hist,
                "ES historico": es_hist,
                "VaR parametrico normal": var_norm,
                "ES parametrico normal": es_norm,
                "VaR EWMA": var_ewma,
                "ES EWMA": es_ewma,
            })

        df = pd.DataFrame(rows).set_index("Fecha")
        # GARCH opcional: puede ser más lento en Colab.
        if self.cfg.garch.get("enabled", True):
            try:
                garch_df = self.rolling_garch_var()
                df = df.join(garch_df, how="left")
            except Exception as e:
                warnings.warn(f"GARCH no pudo estimarse. Se omiten columnas GARCH. Error: {e}")
        self.results["rolling_forecasts"] = df
        return df

    @staticmethod
    def ewma_volatility(train: pd.Series, lam: float = 0.94) -> float:
        x = train.dropna().values
        if len(x) < 5:
            return float(np.nan)
        sigma2 = np.var(x, ddof=1)
        for rt in x:
            sigma2 = lam * sigma2 + (1.0 - lam) * (rt ** 2)
        return float(np.sqrt(max(sigma2, 0.0)))

    def rolling_garch_var(self) -> pd.DataFrame:
        """Rolling one-step VaR/ES GARCH.

        Nota metodológica:
        - `arch` se estima con retornos en porcentaje para mejorar estabilidad numérica.
        - El resultado se devuelve en retornos decimales.
        - Por defecto se refitea cada día (`refit_every=1`) para evitar usar el mismo pronóstico
          en varias fechas. Si se sube `refit_every`, el cálculo se vuelve más rápido pero menos
          estricto para backtesting institucional.
        """
        if not ARCH_AVAILABLE:
            raise ImportError("arch no está instalado. En Colab: %pip install arch")
        r = self.portfolio_returns.dropna()
        lookback = int(self.cfg.garch.get("lookback_days", 504))
        refit_every = int(self.cfg.garch.get("refit_every", 1))
        max_forecasts = int(self.cfg.garch.get("max_forecasts", 750))
        start = max(lookback, len(r) - max_forecasts)
        alpha = self.alpha
        rows = []
        cached = {}
        if refit_every > 1:
            warnings.warn(
                "GARCH está usando refit_every > 1. Es más rápido, pero para validación estricta "
                "se recomienda refit_every=1."
            )

        for i in range(start, len(r)):
            train = r.iloc[i - lookback:i] * 100.0  # arch trabaja mejor con porcentajes
            date = r.index[i]
            if (i - start) % refit_every == 0 or not cached:
                cached = {}
                for dist in ["normal", "t"]:
                    model = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
                    fit = model.fit(disp="off", show_warning=False)
                    fc = fit.forecast(horizon=1, reindex=False)
                    mu = float(fc.mean.iloc[-1, 0])
                    sigma = float(np.sqrt(fc.variance.iloc[-1, 0]))
                    if dist == "normal":
                        q_std = norm.ppf(alpha)
                        q = mu + q_std * sigma
                        es = -mu + sigma * norm.pdf(q_std) / alpha
                    else:
                        nu = float(fit.params.get("nu", 6.0))
                        q_raw = student_t.ppf(alpha, df=nu)
                        scale = math.sqrt((nu - 2.0) / nu) if nu > 2 else 1.0
                        q_std = q_raw * scale
                        q = mu + sigma * q_std
                        # ES analítico de t estandarizada en cola izquierda.
                        if nu > 1:
                            pdf_q = student_t.pdf(q_raw, df=nu)
                            tail_mean_raw = -((nu + q_raw ** 2) / (nu - 1.0)) * pdf_q / alpha
                            tail_mean_std = scale * tail_mean_raw
                            es = -(mu + sigma * tail_mean_std)
                        else:
                            es = np.nan
                    cached[dist] = (q / 100.0, es / 100.0)
            rows.append({
                "Fecha": date,
                "VaR GARCH normal": cached["normal"][0],
                "ES GARCH normal": cached["normal"][1],
                "VaR GARCH t": cached["t"][0],
                "ES GARCH t": cached["t"][1],
            })
        return pd.DataFrame(rows).set_index("Fecha")

    def backtest_var(self, forecasts: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        df = self.results.get("rolling_forecasts") if forecasts is None else forecasts
        if df is None:
            df = self.rolling_var_es()
        actual = df["Retorno real"]
        model_cols = [c for c in df.columns if c.startswith("VaR ")]
        rows = []
        for col in model_cols:
            valid = df[["Retorno real", col]].dropna()
            if valid.empty:
                continue
            exc = valid["Retorno real"] < valid[col]
            N = int(len(valid))
            x = int(exc.sum())
            kupiec_lr, kupiec_p = self.kupiec_test(x, N, self.alpha)
            chr_ind_lr, chr_ind_p, n00, n01, n10, n11 = self.christoffersen_independence_test(exc.astype(int).values)
            cc_lr = kupiec_lr + chr_ind_lr
            cc_p = 1.0 - chi2.cdf(cc_lr, 2)
            rows.append({
                "Modelo": col,
                "N": N,
                "Excepciones": x,
                "Excepciones esperadas": N * self.alpha,
                "Tasa observada": x / N if N else np.nan,
                "LR Kupiec": kupiec_lr,
                "p-value Kupiec": kupiec_p,
                "LR Christoffersen independencia": chr_ind_lr,
                "p-value independencia": chr_ind_p,
                "LR Conditional Coverage": cc_lr,
                "p-value Conditional Coverage": cc_p,
                "n00": n00,
                "n01": n01,
                "n10": n10,
                "n11": n11,
                "Basel traffic light": self.basel_traffic_light(x, N, self.alpha),
                "Estado 5% Kupiec": "Aceptado" if kupiec_p > 0.05 else "Rechazado",
                "Estado 5% CC": "Aceptado" if cc_p > 0.05 else "Rechazado",
            })
        out = pd.DataFrame(rows).set_index("Modelo")
        self.results["var_backtests"] = out
        return out

    @staticmethod
    def kupiec_test(x: int, N: int, p: float) -> Tuple[float, float]:
        eps = 1e-12
        if N <= 0:
            return np.nan, np.nan
        phat = min(max(x / N, eps), 1.0 - eps)
        p = min(max(p, eps), 1.0 - eps)
        ll_null = (N - x) * np.log(1 - p) + x * np.log(p)
        ll_alt = (N - x) * np.log(1 - phat) + x * np.log(phat)
        lr = max(0.0, -2.0 * (ll_null - ll_alt))
        pvalue = 1.0 - chi2.cdf(lr, 1)
        return float(lr), float(pvalue)

    @staticmethod
    def christoffersen_independence_test(exceptions: np.ndarray) -> Tuple[float, float, int, int, int, int]:
        exc = np.asarray(exceptions, dtype=int)
        if len(exc) < 2:
            return np.nan, np.nan, 0, 0, 0, 0
        prev, curr = exc[:-1], exc[1:]
        n00 = int(((prev == 0) & (curr == 0)).sum())
        n01 = int(((prev == 0) & (curr == 1)).sum())
        n10 = int(((prev == 1) & (curr == 0)).sum())
        n11 = int(((prev == 1) & (curr == 1)).sum())
        eps = 1e-12
        pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
        pi01 = n01 / max(n00 + n01, 1)
        pi11 = n11 / max(n10 + n11, 1)
        pi = min(max(pi, eps), 1.0 - eps)
        pi01 = min(max(pi01, eps), 1.0 - eps)
        pi11 = min(max(pi11, eps), 1.0 - eps)
        ll_null = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
        ll_alt = n00 * np.log(1 - pi01) + n01 * np.log(pi01) + n10 * np.log(1 - pi11) + n11 * np.log(pi11)
        lr = max(0.0, -2.0 * (ll_null - ll_alt))
        pvalue = 1.0 - chi2.cdf(lr, 1)
        return float(lr), float(pvalue), n00, n01, n10, n11

    @staticmethod
    def basel_traffic_light(x: int, N: int, p: float) -> str:
        # Generalización binomial del semáforo: verde hasta percentil 95%, amarillo hasta 99.99%.
        green_max = int(binom.ppf(0.95, N, p))
        yellow_max = int(binom.ppf(0.9999, N, p))
        if x <= green_max:
            return "Verde"
        if x <= yellow_max:
            return "Amarillo"
        return "Rojo"

    def backtest_expected_shortfall(self, forecasts: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        df = self.results.get("rolling_forecasts") if forecasts is None else forecasts
        if df is None:
            df = self.rolling_var_es()
        model_names = []
        for var_col in [c for c in df.columns if c.startswith("VaR ")]:
            suffix = var_col.replace("VaR ", "")
            es_col = "ES " + suffix
            if es_col in df.columns:
                model_names.append((suffix, var_col, es_col))
        rows = []
        for name, var_col, es_col in model_names:
            valid = df[["Retorno real", var_col, es_col]].dropna()
            if valid.empty:
                continue
            exc = valid["Retorno real"] < valid[var_col]
            tail = valid.loc[exc]
            if tail.empty:
                rows.append({"Modelo": name, "Excepciones": 0, "Pérdida media observada": np.nan, "ES medio predicho": np.nan, "Residual pérdida-ES": np.nan, "Estado": "Sin excepciones"})
                continue
            observed_loss = -tail["Retorno real"]
            predicted_es = tail[es_col]
            residual = observed_loss - predicted_es
            rows.append({
                "Modelo": name,
                "Excepciones": int(exc.sum()),
                "Pérdida media observada": float(observed_loss.mean()),
                "ES medio predicho": float(predicted_es.mean()),
                "Residual pérdida-ES": float(residual.mean()),
                "Ratio observado/predicho": float(observed_loss.mean() / predicted_es.mean()) if predicted_es.mean() != 0 else np.nan,
                "Estado": "Aceptable/conservador" if residual.mean() <= 0 else "Subestima cola",
            })
        out = pd.DataFrame(rows).set_index("Modelo")
        self.results["es_backtests"] = out
        return out

    def model_governance_summary(self) -> pd.DataFrame:
        """Ranking de modelos para gobierno de riesgo.

        No fuerza que todos los modelos sean aceptados; clasifica qué modelos son defendibles
        para producción según frecuencia, independencia, semáforo y severidad de cola.
        """
        bt = self.results.get("var_backtests", pd.DataFrame())
        esbt = self.results.get("es_backtests", pd.DataFrame())
        if bt.empty:
            return pd.DataFrame()
        rows = []
        for model, row in bt.iterrows():
            suffix = model.replace("VaR ", "")
            es_key = suffix
            score = 0
            reasons = []
            if row.get("Estado 5% Kupiec") == "Aceptado":
                score += 2; reasons.append("Kupiec aceptado")
            else:
                reasons.append("Kupiec rechazado")
            if row.get("Estado 5% CC") == "Aceptado":
                score += 2; reasons.append("Conditional Coverage aceptado")
            else:
                reasons.append("Conditional Coverage rechazado")
            if row.get("Basel traffic light") == "Verde":
                score += 1; reasons.append("Basel verde")
            elif row.get("Basel traffic light") == "Amarillo":
                score += 0.5; reasons.append("Basel amarillo")
            else:
                reasons.append("Basel rojo")
            # Match ES row names approximately.
            es_match = None
            for idx in esbt.index if not esbt.empty else []:
                if idx.lower().replace(" ", "") in suffix.lower().replace(" ", "") or suffix.lower().replace(" ", "") in idx.lower().replace(" ", ""):
                    es_match = idx
                    break
            if es_match is not None:
                ratio = float(esbt.loc[es_match].get("Ratio observado/predicho", np.nan))
                if np.isfinite(ratio):
                    if ratio <= 1.05:
                        score += 1.5; reasons.append("ES conservador/ajustado")
                    elif ratio <= 1.20:
                        score += 0.75; reasons.append("ES subestima moderadamente")
                    else:
                        reasons.append("ES subestima materialmente")
            use_case = "Candidato principal" if score >= 5 else ("Candidato secundario" if score >= 3.5 else "No recomendado para producción")
            rows.append({
                "Modelo": model,
                "Score gobierno": score,
                "Uso recomendado": use_case,
                "Motivos": "; ".join(reasons),
            })
        out = pd.DataFrame(rows).sort_values("Score gobierno", ascending=False).set_index("Modelo")
        self.results["model_governance"] = out
        return out

    # ------------------------------------------------------------------
    # Covarianzas robustas
    # ------------------------------------------------------------------
    @staticmethod
    def regularized_cov(cov: np.ndarray, eps: float = 1e-10) -> np.ndarray:
        cov = np.asarray(cov, dtype=float)
        return cov + eps * np.eye(cov.shape[0])

    def covariance_models(self) -> Dict[str, pd.DataFrame]:
        if self.returns is None:
            raise RuntimeError("Calcula retornos primero.")
        r = self.returns[self.assets]
        covs: Dict[str, pd.DataFrame] = {}
        covs["Histórica"] = r.cov() * self.cfg.trading_days
        covs["EWMA"] = self.ewma_covariance(r, self.cfg.ewma_lambda) * self.cfg.trading_days
        if SKLEARN_AVAILABLE:
            lw = LedoitWolf().fit(r.values)
            covs["Ledoit-Wolf"] = pd.DataFrame(lw.covariance_ * self.cfg.trading_days, index=self.assets, columns=self.assets)
        else:
            warnings.warn("sklearn no disponible; se omite Ledoit-Wolf.")
        self.results["covariance_models"] = covs
        return covs

    @staticmethod
    def ewma_covariance(r: pd.DataFrame, lam: float = 0.94) -> pd.DataFrame:
        x = r.dropna().values
        cov = np.cov(x.T)
        for row in x:
            v = row.reshape(-1, 1)
            cov = lam * cov + (1.0 - lam) * (v @ v.T)
        return pd.DataFrame(cov, index=r.columns, columns=r.columns)

    # ------------------------------------------------------------------
    # Optimización
    # ------------------------------------------------------------------
    def expected_returns_annual(self, r: Optional[pd.DataFrame] = None) -> pd.Series:
        r = self.returns if r is None else r
        return r[self.assets].mean() * self.cfg.trading_days

    def scipy_bounds(self) -> Tuple[Tuple[float, float], ...]:
        return tuple(tuple(self.cfg.asset_bounds[a]) for a in self.assets)

    def scipy_constraints(self, mu: Optional[np.ndarray] = None, target_return: Optional[float] = None) -> List[dict]:
        cons: List[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        for cls, (lb, ub) in self.cfg.class_bounds.items():
            idx = [i for i, a in enumerate(self.assets) if self.cfg.asset_classes[a] == cls]
            if idx:
                cons.append({"type": "ineq", "fun": lambda w, idx=idx, lb=lb: np.sum(w[idx]) - lb})
                cons.append({"type": "ineq", "fun": lambda w, idx=idx, ub=ub: ub - np.sum(w[idx])})
        if target_return is not None and mu is not None:
            cons.append({"type": "ineq", "fun": lambda w, mu=mu, target_return=target_return: np.dot(mu, w) - target_return})
        return cons

    def project_initial_weights(self) -> np.ndarray:
        # Punto inicial factible simple: pesos actuales si cumplen restricciones.
        return self.weights.values.copy()

    def portfolio_stats(self, w: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> Tuple[float, float, float]:
        ret = float(np.dot(mu, w))
        vol = float(np.sqrt(max(np.dot(w, cov @ w), 0.0)))
        sharpe = (ret - self.cfg.risk_free_rate) / vol if vol > 0 else np.nan
        return ret, vol, sharpe

    def optimize_all(self, mu: Optional[pd.Series] = None, cov: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if self.returns is None:
            raise RuntimeError("Calcula retornos primero.")
        mu_s = self.expected_returns_annual() if mu is None else mu.reindex(self.assets)
        cov_m = self.covariance_models().get("Ledoit-Wolf", self.returns.cov() * self.cfg.trading_days) if cov is None else cov.reindex(index=self.assets, columns=self.assets)
        mu_arr = mu_s.values.astype(float)
        cov_arr = self.regularized_cov(cov_m.values.astype(float), eps=1e-8)

        strategies = {}
        strategies["Actual"] = self.weights.values
        strategies["MinVar"] = self.optimize_min_variance(cov_arr)
        strategies["MaxSharpe"] = self.optimize_max_sharpe(mu_arr, cov_arr)
        strategies["RiskParity"] = self.optimize_risk_parity(cov_arr)
        strategies["MaxDiversification"] = self.optimize_max_diversification(cov_arr)
        strategies["RobustMeanVariance"] = self.optimize_robust_mean_variance(mu_arr, cov_arr)
        cvar_w = self.optimize_cvar(self.returns[self.assets])
        if cvar_w is not None:
            strategies["CVaR"] = cvar_w
        self.black_litterman_views_table()
        bl_mu = self.black_litterman_returns(cov_m, self.weights)
        strategies["BlackLittermanMaxSharpe"] = self.optimize_max_sharpe(bl_mu.values, cov_arr)

        rows = []
        for name, w in strategies.items():
            ret, vol, sharpe = self.portfolio_stats(w, mu_arr if not name.startswith("BlackLitterman") else bl_mu.values, cov_arr)
            turnover, cost_usd, cost_pct = self.transaction_costs(w)
            row = {"Estrategia": name, "Retorno anualizado": ret, "Volatilidad anualizada": vol, "Sharpe": sharpe, "Turnover vs actual": turnover, "Costo transacción USD": cost_usd, "Costo transacción %": cost_pct}
            for a, val in zip(self.assets, w):
                row[f"Peso {a}"] = val
            rows.append(row)
        out = pd.DataFrame(rows).set_index("Estrategia")
        self.results["optimization"] = out
        self.results["optimization_diagnostics"] = self.optimization_diagnostics(out)
        if self.optimization_log:
            self.results["optimization_log"] = pd.DataFrame(self.optimization_log)
        return out

    def optimization_diagnostics(self, opt_table: pd.DataFrame) -> pd.DataFrame:
        """Diagnósticos automáticos para detectar fallbacks o soluciones duplicadas."""
        rows = []
        weight_cols = [c for c in opt_table.columns if c.startswith("Peso ")]
        for name in opt_table.index:
            w = opt_table.loc[name, weight_cols].values.astype(float)
            dist_actual = float(np.sum(np.abs(w - self.weights.values)))
            rows.append({
                "Estrategia": name,
                "Turnover vs actual": dist_actual,
                "Suma pesos": float(w.sum()),
                "Peso máximo": float(w.max()),
                "Concentración Herfindahl": float(np.sum(w ** 2)),
                "Diagnóstico": "OK",
            })
        # Marca estrategias casi idénticas a otra solución, útil para auditar CVaR/MinVar.
        for i, name_i in enumerate(opt_table.index):
            w_i = opt_table.loc[name_i, weight_cols].values.astype(float)
            for name_j in opt_table.index[:i]:
                w_j = opt_table.loc[name_j, weight_cols].values.astype(float)
                l1 = float(np.sum(np.abs(w_i - w_j)))
                if name_i != name_j and l1 < 1e-4:
                    rows.append({
                        "Estrategia": name_i,
                        "Turnover vs actual": float(np.sum(np.abs(w_i - self.weights.values))),
                        "Suma pesos": float(w_i.sum()),
                        "Peso máximo": float(w_i.max()),
                        "Concentración Herfindahl": float(np.sum(w_i ** 2)),
                        "Diagnóstico": f"Solución prácticamente idéntica a {name_j}; revisar si es resultado económico o fallback.",
                    })
        return pd.DataFrame(rows).set_index("Estrategia")

    def optimize_min_variance(self, cov: np.ndarray) -> np.ndarray:
        x0 = self.project_initial_weights()
        obj = lambda w: float(w @ cov @ w)
        res = minimize(obj, x0, method="SLSQP", bounds=self.scipy_bounds(), constraints=self.scipy_constraints(), options={"maxiter": 1000})
        return self.check_opt_result(res, "MinVar")

    def optimize_max_sharpe(self, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
        x0 = self.project_initial_weights()
        def obj(w):
            ret, vol, _ = self.portfolio_stats(w, mu, cov)
            return -((ret - self.cfg.risk_free_rate) / vol) if vol > 0 else 1e6
        res = minimize(obj, x0, method="SLSQP", bounds=self.scipy_bounds(), constraints=self.scipy_constraints(), options={"maxiter": 1000})
        return self.check_opt_result(res, "MaxSharpe")

    def optimize_risk_parity(self, cov: np.ndarray) -> np.ndarray:
        x0 = self.project_initial_weights()
        def obj(w):
            port_var = float(w @ cov @ w)
            if port_var <= 0:
                return 1e6
            mrc = cov @ w
            rc = w * mrc / port_var
            target = np.ones_like(w) / len(w)
            return float(np.sum((rc - target) ** 2))
        res = minimize(obj, x0, method="SLSQP", bounds=self.scipy_bounds(), constraints=self.scipy_constraints(), options={"maxiter": 1000})
        return self.check_opt_result(res, "RiskParity")

    def optimize_max_diversification(self, cov: np.ndarray) -> np.ndarray:
        x0 = self.project_initial_weights()
        vols = np.sqrt(np.diag(cov))
        def obj(w):
            port_vol = np.sqrt(max(w @ cov @ w, 0.0))
            if port_vol <= 0:
                return 1e6
            div_ratio = np.dot(w, vols) / port_vol
            return -float(div_ratio)
        res = minimize(obj, x0, method="SLSQP", bounds=self.scipy_bounds(), constraints=self.scipy_constraints(), options={"maxiter": 1000})
        return self.check_opt_result(res, "MaxDiversification")

    def optimize_robust_mean_variance(self, mu: np.ndarray, cov: np.ndarray, risk_aversion: float = 3.0, uncertainty_penalty: float = 0.02) -> np.ndarray:
        x0 = self.project_initial_weights()
        # Penaliza concentración/norma para reducir sensibilidad a errores de media.
        def obj(w):
            return -float(mu @ w - risk_aversion * (w @ cov @ w) - uncertainty_penalty * np.linalg.norm(w, 2))
        res = minimize(obj, x0, method="SLSQP", bounds=self.scipy_bounds(), constraints=self.scipy_constraints(), options={"maxiter": 1000})
        return self.check_opt_result(res, "RobustMeanVariance")

    def current_target_return_annual(self, r: pd.DataFrame) -> float:
        """Target anual para CVaR con restricción de retorno.

        Se usa el retorno esperado anual de la cartera actual sobre la misma ventana.
        Para evitar soluciones defensivas con retorno esperado inferior al activo libre de riesgo,
        se aplica un piso configurable.
        """
        mu_annual = r[self.assets].mean().values * self.cfg.trading_days
        current_ret = float(mu_annual @ self.weights.values)
        cvar_cfg = self.cfg.cvar or {}
        floor_mode = cvar_cfg.get("target_return_floor", "risk_free")
        if floor_mode == "risk_free":
            current_ret = max(current_ret, self.cfg.risk_free_rate)
        return current_ret

    def optimize_cvar(self, r: pd.DataFrame, confidence: Optional[float] = None, target_return_annual: Optional[float] = None) -> Optional[np.ndarray]:
        """Optimización CVaR con restricción explícita de retorno.

        La primera formulación minimiza CVaR sujeto a que el retorno esperado anual sea al menos
        igual al target. Esto evita que CVaR colapse a una cartera tipo mínima varianza con retorno
        esperado demasiado bajo. Si el problema es infactible, cae a una formulación mean-CVaR
        documentada en `optimization_log`, no a una cartera actual silenciosa.
        """
        if not CVXPY_AVAILABLE:
            warnings.warn("cvxpy no disponible; se omite CVaR optimization.")
            self.optimization_log.append({"Estrategia": "CVaR", "Estado": "omitida", "Detalle": "cvxpy no disponible"})
            return None
        confidence = self.cfg.confidence_level if confidence is None else confidence
        alpha = 1.0 - confidence
        R = r[self.assets].dropna().values
        if R.shape[0] < 30:
            self.optimization_log.append({"Estrategia": "CVaR", "Estado": "omitida", "Detalle": "muestra insuficiente"})
            return None
        T, n = R.shape
        mu_daily = R.mean(axis=0)
        cvar_cfg = self.cfg.cvar or {}
        if target_return_annual is None:
            target_return_annual = self.current_target_return_annual(r)
        target_daily = target_return_annual / self.cfg.trading_days
        ridge = float(cvar_cfg.get("ridge_penalty", 1e-6))

        def build_problem(use_target: bool, mean_cvar: bool = False):
            w = cp.Variable(n)
            z = cp.Variable()
            u = cp.Variable(T)
            losses = -R @ w
            constraints = [cp.sum(w) == 1, u >= 0, u >= losses - z]
            for i, a in enumerate(self.assets):
                lb, ub = self.cfg.asset_bounds[a]
                constraints += [w[i] >= lb, w[i] <= ub]
            for cls, (lb, ub) in self.cfg.class_bounds.items():
                idx = [i for i, a in enumerate(self.assets) if self.cfg.asset_classes[a] == cls]
                if idx:
                    constraints += [cp.sum(w[idx]) >= lb, cp.sum(w[idx]) <= ub]
            if use_target:
                constraints += [mu_daily @ w >= target_daily]
            cvar = z + (1.0 / (alpha * T)) * cp.sum(u)
            if mean_cvar:
                tradeoff = float(cvar_cfg.get("mean_cvar_tradeoff", 4.0))
                objective = cp.Minimize(cvar - tradeoff * (mu_daily @ w) + ridge * cp.sum_squares(w))
            else:
                objective = cp.Minimize(cvar + ridge * cp.sum_squares(w))
            return cp.Problem(objective, constraints), w

        solver_sequence = ["CLARABEL", "ECOS", "SCS"]
        attempts = [
            ("MinCVaR con target de retorno", True, False),
            ("Mean-CVaR sin target explícito", False, True),
        ]
        for attempt_name, use_target, mean_cvar in attempts:
            prob, w_var = build_problem(use_target=use_target, mean_cvar=mean_cvar)
            for solver in solver_sequence:
                try:
                    prob.solve(solver=solver, verbose=False)
                    status_ok = prob.status in {"optimal", "optimal_inaccurate"}
                    if status_ok and w_var.value is not None:
                        ans = np.asarray(w_var.value, dtype=float).ravel()
                        ans[ans < 1e-8] = 0.0
                        if ans.sum() <= 0 or not np.isfinite(ans).all():
                            continue
                        ans = ans / ans.sum()
                        self.optimization_log.append({
                            "Estrategia": "CVaR",
                            "Estado": "convergió",
                            "Formulación": attempt_name,
                            "Solver": solver,
                            "Target retorno anual": target_return_annual if use_target else np.nan,
                            "Valor objetivo": float(prob.value) if prob.value is not None else np.nan,
                        })
                        return ans
                except Exception as exc:
                    self.optimization_log.append({
                        "Estrategia": "CVaR",
                        "Estado": "falló intento",
                        "Formulación": attempt_name,
                        "Solver": solver,
                        "Detalle": str(exc)[:180],
                    })
                    continue
        warnings.warn("CVaR optimization no convergió en ninguna formulación.")
        self.optimization_log.append({"Estrategia": "CVaR", "Estado": "no convergió", "Detalle": "sin fallback silencioso"})
        return None

    def check_opt_result(self, res, name: str) -> np.ndarray:
        if not res.success:
            warnings.warn(f"Optimización {name} no convergió: {res.message}. Se devuelven pesos actuales.")
            self.optimization_log.append({"Estrategia": name, "Estado": "no convergió", "Detalle": str(res.message)})
            return self.weights.values.copy()
        self.optimization_log.append({"Estrategia": name, "Estado": "convergió", "Detalle": str(res.message)})
        w = np.asarray(res.x, dtype=float)
        w[np.abs(w) < 1e-10] = 0.0
        w = w / w.sum()
        return w

    def black_litterman_views_table(self) -> pd.DataFrame:
        views = (self.cfg.black_litterman or {}).get("views", [])
        rows = []
        for v in views:
            rows.append({
                "Vista": v.get("name", "Vista sin nombre"),
                "Pesos relativos": json.dumps(v.get("weights", {}), ensure_ascii=False),
                "Valor anual esperado": float(v.get("value", np.nan)),
                "Confianza": float(v.get("confidence", np.nan)),
            })
        out = pd.DataFrame(rows)
        self.results["black_litterman_views"] = out
        return out

    def black_litterman_returns(self, cov: pd.DataFrame, market_weights: pd.Series) -> pd.Series:
        cfg = self.cfg.black_litterman or {}
        tau = float(cfg.get("tau", 0.05))
        delta = float(cfg.get("risk_aversion", 2.5))
        Sigma = cov.reindex(index=self.assets, columns=self.assets).values
        w_mkt = market_weights.reindex(self.assets).values
        pi = delta * Sigma @ w_mkt
        views = cfg.get("views", [])
        if not views:
            return pd.Series(pi, index=self.assets, name="BL posterior")
        P, Q, omega_diag = [], [], []
        tauSigma = tau * Sigma
        for view in views:
            row = np.zeros(len(self.assets))
            for asset, weight in view.get("weights", {}).items():
                if asset in self.assets:
                    row[self.assets.index(asset)] = float(weight)
            if np.allclose(row, 0):
                continue
            P.append(row)
            Q.append(float(view["value"]))
            conf = float(view.get("confidence", 0.5))
            conf = min(max(conf, 0.01), 0.99)
            base_unc = float(row @ tauSigma @ row.T)
            omega_diag.append(base_unc * (1 - conf) / conf + 1e-8)
        if not P:
            return pd.Series(pi, index=self.assets, name="BL posterior")
        P = np.vstack(P)
        Q = np.asarray(Q)
        Omega = np.diag(omega_diag)
        inv_tauSigma = np.linalg.pinv(tauSigma)
        inv_Omega = np.linalg.pinv(Omega)
        posterior_cov_part = np.linalg.pinv(inv_tauSigma + P.T @ inv_Omega @ P)
        posterior_mu = posterior_cov_part @ (inv_tauSigma @ pi + P.T @ inv_Omega @ Q)
        return pd.Series(posterior_mu, index=self.assets, name="BL posterior")

    def transaction_costs(self, new_weights: np.ndarray) -> Tuple[float, float, float]:
        turnover = float(np.sum(np.abs(new_weights - self.weights.values)))
        cost_pct = turnover * self.cfg.transaction_cost_bps / 10_000.0
        cost_usd = cost_pct * self.cfg.initial_investment
        return turnover, cost_usd, cost_pct

    # ------------------------------------------------------------------
    # Walk-forward rebalancing
    # ------------------------------------------------------------------
    def walk_forward_rebalancing(self) -> pd.DataFrame:
        if self.returns is None:
            raise RuntimeError("Calcula retornos primero.")
        wf_cfg = self.cfg.walk_forward or {}
        if not wf_cfg.get("enabled", True):
            return pd.DataFrame()
        strategies = list(wf_cfg.get("strategies", ["Actual", "MinVar", "MaxSharpe"]))
        lookback = int(wf_cfg.get("lookback_days", 504))
        step = int(wf_cfg.get("rebalance_step_days", 21))
        max_periods = int(wf_cfg.get("max_periods", 60))
        r = self.returns[self.assets].dropna()
        if len(r) < lookback + step:
            warnings.warn("No hay suficientes datos para walk-forward.")
            return pd.DataFrame()
        starts = list(range(lookback, len(r) - 1, step))[-max_periods:]
        daily_returns_by_strategy = {s: [] for s in strategies}
        dates_by_strategy = {s: [] for s in strategies}
        previous_weights = {s: self.weights.values.copy() for s in strategies}
        weights_log = []

        for start in starts:
            end = min(start + step, len(r))
            train = r.iloc[start - lookback:start]
            hold = r.iloc[start:end]
            mu = train.mean().values * self.cfg.trading_days
            cov = self.regularized_cov(self.ewma_covariance(train, self.cfg.ewma_lambda).values * self.cfg.trading_days, eps=1e-8)
            w_map: Dict[str, np.ndarray] = {}
            for s in strategies:
                try:
                    if s == "Actual":
                        w_map[s] = self.weights.values.copy()
                    elif s == "MinVar":
                        w_map[s] = self.optimize_min_variance(cov)
                    elif s == "MaxSharpe":
                        w_map[s] = self.optimize_max_sharpe(mu, cov)
                    elif s == "RiskParity":
                        w_map[s] = self.optimize_risk_parity(cov)
                    elif s == "MaxDiversification":
                        w_map[s] = self.optimize_max_diversification(cov)
                    elif s == "CVaR":
                        target_ret = self.current_target_return_annual(train)
                        candidate = self.optimize_cvar(train, target_return_annual=target_ret)
                        w_map[s] = candidate if candidate is not None else previous_weights.get(s, self.weights.values.copy())
                    else:
                        continue
                except Exception as e:
                    warnings.warn(f"Walk-forward {s} falló en {hold.index[0]}: {e}. Usa pesos previos.")
                    w_map[s] = previous_weights.get(s, self.weights.values.copy())

            for s, w in w_map.items():
                period_ret = hold.dot(w).copy()
                turnover = float(np.sum(np.abs(w - previous_weights[s])))
                cost_return = turnover * self.cfg.transaction_cost_bps / 10_000.0
                if len(period_ret) > 0:
                    period_ret.iloc[0] -= cost_return
                daily_returns_by_strategy[s].extend(period_ret.values.tolist())
                dates_by_strategy[s].extend(period_ret.index.tolist())
                previous_weights[s] = w.copy()
                log_row = {"Fecha rebalanceo": hold.index[0], "Estrategia": s, "Turnover": turnover, "Costo retorno": cost_return}
                for a, val in zip(self.assets, w):
                    log_row[f"Peso {a}"] = val
                weights_log.append(log_row)

        metrics_rows = []
        returns_panel = {}
        for s in strategies:
            ser = pd.Series(daily_returns_by_strategy[s], index=pd.DatetimeIndex(dates_by_strategy[s]), name=s)
            returns_panel[s] = ser
            m = self.performance_metrics(ser)
            m["Estrategia"] = s
            metrics_rows.append(m)
        metrics = pd.DataFrame(metrics_rows).set_index("Estrategia")
        returns_panel_df = pd.DataFrame(returns_panel).dropna(how="all")
        weights_log_df = pd.DataFrame(weights_log)
        self.results["walk_forward_metrics"] = metrics
        self.results["walk_forward_returns"] = returns_panel_df
        self.results["walk_forward_weights"] = weights_log_df
        return metrics

    # ------------------------------------------------------------------
    # Outputs: tablas, gráficos, reporte
    # ------------------------------------------------------------------
    def save_tables(self) -> None:
        for name, obj in self.results.items():
            if isinstance(obj, pd.DataFrame):
                obj.to_csv(self.output_dir / f"{name}.csv", index=True)
            elif isinstance(obj, dict) and name == "covariance_models":
                for k, v in obj.items():
                    v.to_csv(self.output_dir / f"covariance_{k.replace(' ', '_')}.csv")
        # Guardar config usado
        (self.output_dir / "config_usado.yaml").write_text(getattr(self.cfg, "_raw_yaml", CONFIG_YAML), encoding="utf-8")

    def plot_correlation(self) -> None:
        if self.returns is None:
            return
        plt.figure(figsize=(9, 6))
        sns.heatmap(self.returns.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
        plt.title("Matriz de correlación del portafolio multi-activo")
        plt.tight_layout()
        plt.savefig(self.output_dir / "matriz_correlacion.png", dpi=160)
        plt.close()

    def plot_efficient_frontier(self, n: int = 5000) -> None:
        opt = self.results.get("optimization")
        if self.returns is None or opt is None:
            return
        mu = self.expected_returns_annual().values
        cov = self.results.get("covariance_models", {}).get("Ledoit-Wolf", self.returns.cov() * self.cfg.trading_days).values
        rows = []
        for _ in range(n):
            w = self.rng.random(len(self.assets))
            w = w / w.sum()
            ret, vol, sharpe = self.portfolio_stats(w, mu, cov)
            rows.append((ret, vol, sharpe))
        sims = pd.DataFrame(rows, columns=["Retorno", "Volatilidad", "Sharpe"])
        plt.figure(figsize=(10, 7))
        sc = plt.scatter(sims["Volatilidad"] * 100, sims["Retorno"] * 100, c=sims["Sharpe"], s=8, alpha=0.35)
        plt.colorbar(sc, label="Sharpe")
        for strategy in ["Actual", "MinVar", "MaxSharpe", "RiskParity", "CVaR", "BlackLittermanMaxSharpe"]:
            if strategy in opt.index:
                plt.scatter(opt.loc[strategy, "Volatilidad anualizada"] * 100, opt.loc[strategy, "Retorno anualizado"] * 100, s=140, marker="*", label=strategy)
        plt.title("Nube de portafolios y soluciones de optimización")
        plt.xlabel("Volatilidad anualizada (%)")
        plt.ylabel("Retorno esperado anualizado (%)")
        plt.legend()
        plt.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(self.output_dir / "frontera_eficiente.png", dpi=160)
        plt.close()

    def build_dashboard(self) -> Optional[Path]:
        if not PLOTLY_AVAILABLE or self.prices is None or self.portfolio_returns is None:
            warnings.warn("Plotly/precios/retornos no disponibles. Se omite dashboard.")
            return None
        _, dd, equity = self.max_drawdown(self.portfolio_returns)
        forecasts = self.results.get("rolling_forecasts")
        opt = self.results.get("optimization")
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Precios normalizados base 100",
                "Distribución de retornos y umbrales VaR/ES",
                "Drawdown histórico",
                "Backtesting rolling / optimización",
            ),
            specs=[[{"type": "scatter"}, {"type": "histogram"}], [{"type": "scatter"}, {"type": "scatter"}]],
        )
        norm_prices = self.prices / self.prices.iloc[0] * 100
        for a in self.assets:
            fig.add_trace(go.Scatter(x=norm_prices.index, y=norm_prices[a], name=a, mode="lines"), row=1, col=1)
        fig.add_trace(go.Histogram(x=self.portfolio_returns, name="Retorno portafolio", nbinsx=80, opacity=0.65), row=1, col=2)
        var_table = self.results.get("var_es_static")
        if isinstance(var_table, pd.DataFrame):
            for _, row in var_table.iterrows():
                if row["Modelo"] in ["Histórico", "Paramétrico normal", "EVT POT-GPD"]:
                    fig.add_vline(x=row["Umbral retorno"], line_dash="dash", annotation_text=row["Modelo"], row=1, col=2)
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name="Drawdown", mode="lines", fill="tozeroy"), row=2, col=1)
        if isinstance(forecasts, pd.DataFrame):
            fig.add_trace(go.Scatter(x=forecasts.index, y=forecasts["Retorno real"], name="Retorno real", mode="lines"), row=2, col=2)
            for col in ["VaR historico", "VaR EWMA", "VaR GARCH t"]:
                if col in forecasts.columns:
                    fig.add_trace(go.Scatter(x=forecasts.index, y=forecasts[col], name=col, mode="lines"), row=2, col=2)
        if isinstance(opt, pd.DataFrame):
            # Se guarda tabla aparte; no se sobrecarga dashboard.
            pass
        fig.update_layout(title=self.cfg.project_name, height=900, width=1300, template="plotly_white", showlegend=True)
        path = self.output_dir / "dashboard_riesgo.html"
        fig.write_html(path)
        self.results["dashboard_path"] = str(path)
        return path

    def build_report_html(self) -> Path:
        perf = self.results.get("performance_metrics", pd.Series(dtype=float))
        var = self.results.get("var_es_static", pd.DataFrame())
        bt = self.results.get("var_backtests", pd.DataFrame())
        esbt = self.results.get("es_backtests", pd.DataFrame())
        gov = self.results.get("model_governance", pd.DataFrame())
        opt = self.results.get("optimization", pd.DataFrame())
        opt_diag = self.results.get("optimization_diagnostics", pd.DataFrame())
        opt_log = self.results.get("optimization_log", pd.DataFrame())
        bl_views = self.results.get("black_litterman_views", pd.DataFrame())
        wf = self.results.get("walk_forward_metrics", pd.DataFrame())
        dashboard_rel = "dashboard_riesgo.html"
        def table_html(obj):
            if isinstance(obj, pd.Series):
                return obj.to_frame("Valor").to_html(float_format=lambda x: f"{x:,.4f}")
            if isinstance(obj, pd.DataFrame) and not obj.empty:
                return obj.to_html(float_format=lambda x: f"{x:,.4f}")
            return "<p>No disponible.</p>"

        # Conclusión automática compacta.
        try:
            best_model = gov.index[0] if isinstance(gov, pd.DataFrame) and not gov.empty else "No determinado"
        except Exception:
            best_model = "No determinado"
        try:
            var_hist_usd = float(var.loc[var["Modelo"] == "Histórico", "VaR USD"].iloc[0])
            es_hist_usd = float(var.loc[var["Modelo"] == "Histórico", "Expected Shortfall USD"].iloc[0])
        except Exception:
            var_hist_usd, es_hist_usd = np.nan, np.nan
        try:
            sharpe_actual = float(perf.get("Sharpe", np.nan))
            mdd_actual = float(perf.get("Máximo drawdown", np.nan))
        except Exception:
            sharpe_actual, mdd_actual = np.nan, np.nan
        try:
            wf_best = wf["Sharpe"].astype(float).idxmax() if isinstance(wf, pd.DataFrame) and not wf.empty else "No determinado"
        except Exception:
            wf_best = "No determinado"

        html = f"""
        <html><head><meta charset='utf-8'><title>{self.cfg.project_name}</title>
        <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; line-height: 1.45; }}
        h1, h2 {{ color: #0B1F3A; }}
        table {{ border-collapse: collapse; margin: 16px 0; font-size: 13px; max-width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: right; }}
        th {{ background: #f2f4f8; }}
        .note {{ background: #eef6ff; border-left: 5px solid #3178c6; padding: 12px; }}
        .warn {{ background: #fff6e6; border-left: 5px solid #e69500; padding: 12px; }}
        .ok {{ background: #edf9f0; border-left: 5px solid #2f9e44; padding: 12px; }}
        code {{ background: #f4f4f4; padding: 2px 4px; }}
        </style></head><body>
        <h1>{self.cfg.project_name}</h1>
        <div class='note'>
        <b>Resumen:</b> motor de riesgo de mercado con VaR, Expected Shortfall, backtesting rolling,
        Kupiec, Christoffersen, Basel Traffic Light, EVT, EWMA, GARCH, optimización robusta y walk-forward.
        Esta versión corrige la optimización CVaR para evitar fallbacks silenciosos, documenta views de
        Black-Litterman y genera ranking de gobierno de modelos.
        </div>
        <h2>0. Conclusión ejecutiva automática</h2>
        <div class='ok'>
        <p><b>Modelo de VaR recomendado por gobierno:</b> {best_model}.</p>
        <p><b>Riesgo diario histórico:</b> VaR 99% ≈ USD {var_hist_usd:,.0f}; Expected Shortfall histórico ≈ USD {es_hist_usd:,.0f}.</p>
        <p><b>Eficiencia actual:</b> Sharpe ≈ {sharpe_actual:,.3f}; máximo drawdown ≈ {mdd_actual:,.2%}.</p>
        <p><b>Mejor estrategia walk-forward por Sharpe:</b> {wf_best}. Esta validación prima resultados fuera de muestra por sobre óptimos in-sample.</p>
        </div>
        <h2>1. Métricas ejecutivas del portafolio actual</h2>{table_html(perf)}
        <h2>2. VaR y Expected Shortfall estáticos</h2>{table_html(var)}
        <h2>3. Backtesting de VaR</h2>{table_html(bt)}
        <h2>4. Backtesting simple de Expected Shortfall</h2>{table_html(esbt)}
        <h2>5. Gobierno y ranking de modelos</h2>{table_html(gov)}
        <div class='warn'>
        <b>Nota de validación:</b> que un modelo sea rechazado no implica error de código; implica que, bajo esta muestra
        y estos supuestos, no cumple la cobertura o independencia exigida para uso principal. Esto es deseable en un
        motor institucional porque evita seleccionar modelos por apariencia.
        </div>
        <h2>6. Optimización de portafolio</h2>{table_html(opt)}
        <h2>7. Diagnóstico de optimización y fallbacks</h2>{table_html(opt_diag)}
        <h2>8. Log de optimización</h2>{table_html(opt_log)}
        <h2>9. Views Black-Litterman utilizadas</h2>{table_html(bl_views)}
        <h2>10. Walk-forward rebalancing</h2>{table_html(wf)}
        <h2>11. Dashboard interactivo</h2>
        <p>Abrir: <a href='{dashboard_rel}'>{dashboard_rel}</a></p>
        <h2>Limitaciones metodológicas</h2>
        <p>Los resultados dependen de datos históricos, supuestos de distribución, ventanas de calibración,
        restricciones elegidas y costos de transacción. No constituye recomendación de inversión. Los modelos GARCH
        se estiman con retornos en porcentaje y se reportan nuevamente como retornos decimales. Para validación estricta,
        el parámetro recomendado es <code>garch.refit_every: 1</code>.</p>
        </body></html>
        """
        path = self.output_dir / "reporte_ejecutivo.html"
        path.write_text(html, encoding="utf-8")
        self.results["report_path"] = str(path)
        return path

    def run_all(self) -> Dict[str, Any]:
        self.download_prices()
        self.compute_returns()
        self.results["performance_metrics"] = self.performance_metrics()
        self.results["var_es_static"] = self.var_es_static()
        self.results["rolling_forecasts"] = self.rolling_var_es()
        self.results["var_backtests"] = self.backtest_var()
        self.results["es_backtests"] = self.backtest_expected_shortfall()
        self.results["model_governance"] = self.model_governance_summary()
        self.results["covariance_models"] = self.covariance_models()
        self.results["optimization"] = self.optimize_all()
        self.results["walk_forward_metrics"] = self.walk_forward_rebalancing()
        self.plot_correlation()
        self.plot_efficient_frontier()
        self.build_dashboard()
        self.build_report_html()
        self.save_tables()
        return self.results


def print_key_results(engine: RiskPortfolioEngine) -> None:
    print("\n=== MÉTRICAS EJECUTIVAS ===")
    print(engine.results.get("performance_metrics"))
    print("\n=== VaR / ES ESTÁTICO ===")
    print(engine.results.get("var_es_static"))
    print("\n=== BACKTESTING VaR: KUPIEC + CHRISTOFFERSEN + BASEL ===")
    print(engine.results.get("var_backtests"))
    print("\n=== BACKTESTING EXPECTED SHORTFALL ===")
    print(engine.results.get("es_backtests"))
    print("\n=== GOBIERNO DE MODELOS ===")
    print(engine.results.get("model_governance"))
    print("\n=== OPTIMIZACIÓN ===")
    print(engine.results.get("optimization"))
    print("\n=== WALK-FORWARD ===")
    print(engine.results.get("walk_forward_metrics"))
    print("\nArchivos generados en:", engine.output_dir.resolve())


if __name__ == "__main__":
    cfg = EngineConfig.from_yaml(CONFIG_YAML)
    engine = RiskPortfolioEngine(cfg)
    engine.run_all()
    print_key_results(engine)
