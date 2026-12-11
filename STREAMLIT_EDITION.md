# Ulil Financial Intelligence Terminal — Streamlit Edition

This is an independent browser-based Streamlit adaptation in `streamlit_app/`. It does not replace, compile, or embed the native C++/Qt desktop application.

## Workspaces

- **Advanced Market Monitor:** global index snapshot, editable watchlist, multi-panel price chart, instrument details, and provider-supplied best bid/ask snapshot where available. A full order-book ladder is not fabricated when the data provider does not supply depth.
- **Global Market Intelligence:** global equity indices, major FX pairs, US Treasury yield indices, selected bond ETF price proxies, commodity futures and an economic-calendar CSV import/template.
- **Advanced Equity Screener:** editable IDX / US ticker universe with daily change, RSI, moving-average trend, average share volume, P/E, forward P/E, P/B, market capitalization, margins, ROE and dividend yield filters; CSV export.
- **Equity Research:** company profile, annual / quarterly financial statements when supplied by Yahoo Finance, fundamental ratios, price history, moving averages, RSI, MACD, Bollinger Bands, and a configurable EPS × P/E valuation illustration.
- **Portfolio Analytics:** normalized asset weights, portfolio growth, benchmark comparison, annualized risk statistics, asset allocation, return contribution, correlation matrix, and a long-only Monte Carlo portfolio frontier.
- **Quant Research:** technical indicator matrix, multi-asset correlation, annualized and downside volatility, historical drawdown, VaR / CVaR, and moving-average strategy diagnostics.
- **Workspace Layout:** Market Desk, Research Desk, Portfolio & Risk, and Macro Desk panel presets. Streamlit supports column-based arrangements, not native Qt-style free docking or arbitrary drag-resizing.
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
- IDX and US heatmaps use selected sample universes; they are not full-market constituent feeds.
- Yahoo Finance does not provide a complete order-book depth feed in this application. Best bid/ask fields are shown only when present in provider metadata.
- Treasury yield symbols are yield-index quotes; Treasury ETFs are market-price proxies and are not yields. No Indonesian government bond yield feed is connected.
- The economic calendar is an import workflow. No live calendar feed is connected, and the application does not invent event dates or impact ratings.
- Coal and LME nickel prices are not represented as live quotes unless a reliable provider symbol is explicitly configured and returns data.
- Screener fundamentals are provider-reported fields and may be unavailable or defined differently across markets. Average share volume is not monetary turnover.
- Valuation is a simple EPS × assumed P/E illustration, not a full DCF, broker target price, or investment recommendation.
- Portfolio optimization is a long-only random-portfolio simulation using historical returns, not a guaranteed optimum or forward forecast.
- Quant risk statistics and backtests are historical diagnostics. They do not guarantee future outcomes and may omit slippage, taxes, liquidity constraints, financing costs and some corporate actions.
- No live order routing, brokerage connection, or trade execution is implemented.
- This application is for research and education, not investment advice.

## Project and trademark notice

This Streamlit workspace is an independent adaptation and is not the official Fincept desktop product. Fincept and related marks belong to their respective owners. Review the upstream repository's AGPL-3.0 license and applicable trademark requirements before distributing or offering modified versions publicly. Keep applicable source and license notices with redistributed AGPL-covered code.

## Additional research modules (feature-parity work)

The Streamlit adaptation now includes three additional working modules:

- **News & Intelligence** — searches provider headlines through Yahoo Finance and displays available publisher, publication time, and article links. Coverage and freshness depend on the provider.
- **Economic Dashboard** — retrieves annual country indicators from the public World Bank API (GDP growth, inflation, unemployment, current account, and savings). These are published annual observations, not live market data.
- **Derivatives & Fixed Income** — Black–Scholes–Merton European option price and Greeks, plus fixed-coupon bond price, duration, and convexity calculators. These are simplified analytical models, not a full QuantLib suite.
- **Paper Trading** — records simulated buy/sell orders against the latest available Yahoo Finance close, tracks cash and positions, and exports the session transaction history. It does not connect to a broker or execute real orders.

Paper Trading state is held in the Streamlit session and is not durable storage. The market-data provider may delay quotes. The app must not represent simulated orders, delayed prices, or annual macro observations as live execution or real-time data.

### Feature parity boundaries

The public Fincept open-source repository and Enterprise edition do not expose identical capabilities. This web adaptation implements selected research workflows using available public data providers. It does not claim parity for proprietary datasets, private Enterprise services, all 100+ native connectors, the full native Qt screen set, or live broker execution. Additional modules should be implemented only when a usable data source, API permission, and testable workflow are available.
