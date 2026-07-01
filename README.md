# Risk Portfolio Engine

Motor de riesgo de mercado y optimización de portafolios, listo para correr en VS Code.

## Qué hace

- Descarga precios ajustados con `yfinance`.
- Calcula retornos, volatilidad, drawdown, Sharpe, Sortino y Calmar.
- Estima VaR y Expected Shortfall: histórico, paramétrico normal, Monte Carlo normal, Monte Carlo t-Student y EVT POT-GPD.
- Ejecuta backtesting rolling con Kupiec, Christoffersen, Conditional Coverage y Basel Traffic Light.
- Evalúa Expected Shortfall.
- Selecciona modelos mediante gobierno de modelos.
- Optimiza portafolios con MinVar, MaxSharpe, RiskParity, Maximum Diversification, Robust Mean-Variance, CVaR y Black-Litterman.
- Ejecuta walk-forward rebalancing.
- Exporta CSV, PNG, dashboard HTML y reporte ejecutivo HTML.

## Estructura

```text
risk_portfolio_engine_vscode/
├── main.py
├── config/
│   └── config.yaml
├── src/
│   └── risk_portfolio_engine/
│       ├── __init__.py
│       └── engine.py
├── tests/
├── outputs/
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Cómo correr en VS Code

Abre la carpeta `risk_portfolio_engine_vscode` en VS Code y ejecuta en la terminal:

```bash
python -m venv .venv
```

En Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

En macOS/Linux:

```bash
source .venv/bin/activate
```

Instala dependencias:

```bash
pip install -r requirements.txt
pip install -e .
```

Corre el motor:

```bash
python main.py --config config/config.yaml
```

Los resultados se guardan en:

```text
outputs/
```

Archivos principales generados:

```text
outputs/reporte_ejecutivo.html
outputs/dashboard_riesgo.html
outputs/matriz_correlacion.png
outputs/frontera_eficiente.png
outputs/*.csv
```


## Parámetros importantes

Edita `config/config.yaml` para cambiar activos, pesos, límites, capital inicial, horizonte, nivel de confianza, GARCH, walk-forward y costos de transacción.

Para una corrida rápida, puedes cambiar:

```yaml
garch:
  enabled: true
  refit_every: 5
  max_forecasts: 500
```

Para una validación más estricta, deja:

```yaml
garch:
  enabled: true
  refit_every: 1
```

El motor utiliza como principales inputs la lista de activos financieros, los pesos iniciales del portafolio, el monto de inversión, el horizonte histórico, el nivel de confianza para VaR/Expected Shortfall y los parámetros de backtesting, optimización y walk-forward. Estos inputs se definen en el archivo config/config.yaml, por lo que no es necesario modificar directamente el código fuente para cambiar el análisis. Los precios históricos de los activos se descargan automáticamente desde Yahoo Finance mediante la librería yfinance, usando los tickers definidos en la configuración, por ejemplo SPY, AAPL, TLT, IEF, LQD y AGG. Para analizar otro portafolio, basta con editar config/config.yaml: cambiar la lista de assets, ajustar los weights para que sumen 1, modificar initial_investment, confidence_level, lookback_window, fechas, restricciones por activo o clase de activo, y luego ejecutar nuevamente python main.py --config config/config.yaml.


## Nota

Los resultados dependen de datos históricos y supuestos del modelo. No constituye recomendación de inversión.
