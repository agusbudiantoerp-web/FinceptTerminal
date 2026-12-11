# Fincept Web Terminal — Streamlit Edition

This is a separate browser-based adaptation in `streamlit_app/`. It does not replace or modify the native C++/Qt desktop application.

## Current preview modules
- Market Dashboard: index snapshots and editable market watch.
- Equity Research: price history, company profile, moving averages, momentum, volatility and drawdown.
- Portfolio Analytics: weighted historical returns, CAGR, volatility, Sharpe ratio and drawdown.
- Backtesting: long-only moving-average crossover with configurable transaction costs.

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

## Deploy
In Streamlit Community Cloud, select this repository, branch `streamlit-web-terminal`, and main file path `streamlit_app/app.py`. The root `requirements.txt` contains the web app dependencies.

## Important
- The native desktop application remains unchanged.
- This is an independent Streamlit UI, not a Qt-to-browser conversion.
- Fincept Python analytics will be integrated selectively after reviewing each module's dependencies, invocation contract and licence obligations.
- Yahoo Finance availability and data coverage are not guaranteed.
- No live trading or order execution is implemented.
- Review the repository's AGPL-3.0 licence before public hosting or distribution of modifications.
