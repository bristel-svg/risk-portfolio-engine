from __future__ import annotations

import argparse
from pathlib import Path

from risk_portfolio_engine import EngineConfig, RiskPortfolioEngine, print_key_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Motor institucional de riesgo de mercado y optimización de portafolios."
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Ruta al archivo YAML de configuración.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")

    cfg = EngineConfig.from_yaml(config_path.read_text(encoding="utf-8"))
    engine = RiskPortfolioEngine(cfg)
    engine.run_all()
    print_key_results(engine)


if __name__ == "__main__":
    main()
