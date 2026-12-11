# Ulil Financial Intelligence Terminal — Streamlit Edition

This is an independent browser-based Streamlit adaptation in `streamlit_app/`. It does not replace, compile, or embed the native C++/Qt desktop application.

## Workspaces

- **Advanced Market Monitor:** global index snapshot, editable watchlist, multi-panel price chart, instrument details, and provider-supplied best bid/ask snapshot where available. A full order-book ladder is not fabricated when the data provider does not supply depth.
- **Market Dashboard / Heatmap:** daily-performance heatmap for selected IDX / US sample universes.
- **Planned modules:** Global Market Intelligence, Advanced Equity Screener, Quant Research, and additional Workspace Layout presets are being developed incrementally.\n- **Equity Research:** company profile, annual / quarterly financial statements when supplied by Yahoo Finance, fundamental ratios, price history, moving averages, RSI, MACD, Bollinger Bands, and a configurable EPS × P/E valuation illustration.
- **Portfolio Analytics:** normalized asset weights, portfolio growth, benchmark comparison, annualized risk statistics, asset allocation, return contribution, correlation matrix, and a long-only Monte Carlo portfolio frontier.
- **Backtesting:** configurable moving-average crossover, RSI mean-reversion, momentum breakout, and buy-and-hold strategies; transaction-cost assumption, benchmark comparison, equity curve, trade-event history, and risk metrics.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

## Deploy

In Streamlit Community Cloud, select this repository, branch `streamlit-web-terminal`, and main file path `streamlit_app/app.py`. The root `requirements.txt` contains the web app dependencies.

## Data and model limitations

- Market and company data are requested from Yahoo Finance. Availability, coverage, delay, field definitions and historical depth depend on the provider and ticker.
- IDX and US heatmaps use explicitly selected sample universes; they are not full-market constituent feeds.
- Valuation is a simple EPS × assumed P/E illustration, not a full DCF, broker target price, or investment recommendation.
- Portfolio optimization is a long-only random-portfolio simulation using historical returns, not a guaranteed optimum or forward forecast.
- Backtests are historical simulations. Slippage, taxes, liquidity constraints, financing costs and all corporate-action effects may not be fully represented.
- No live order routing, brokerage connection, or trade execution is implemented.
- This application is for research and education, not investment advice.

## Project and trademark notice

This Streamlit workspace is an independent adaptation and is not the official Fincept desktop product. Fincept and related marks belong to their respective owners. Review the upstream repository's AGPL-3.0 license and applicable trademark requirements before distributing or offering modified versions publicly. Keep applicable source and license notices with redistributed AGPL-covered code.
