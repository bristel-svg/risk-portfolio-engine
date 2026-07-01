# Metodología

## Riesgo

El motor calcula VaR y Expected Shortfall al nivel de confianza definido en `config.yaml`. Los modelos principales son histórico rolling, paramétrico normal rolling, EWMA y GARCH. También incluye EVT para riesgo de cola.

## Backtesting

Se aplican pruebas de Kupiec, Christoffersen Independence Test y Conditional Coverage. También se reporta Basel Traffic Light.

## Optimización

Se comparan estrategias estáticas e in-sample con validación walk-forward. El motor no asume que el óptimo in-sample es necesariamente mejor fuera de muestra.

## Gobierno de modelos

El ranking combina cobertura, independencia, semáforo Basel y diagnóstico de ES.
