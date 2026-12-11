# Ulil Financial Intelligence Terminal — Streamlit Edition

This is an independent browser-based Streamlit adaptation in `streamlit_app/`. It does not replace, compile, or embed the native C++/Qt desktop application.

## Workspaces

- **Advanced Market Monitor:** global index snapshot, editable watchlist, multi-panel price chart, instrument details, and provider-supplied best bid/ask snapshot where available. A full order-book ladder is not fabricated when the data provider does not supply depth.
- **Global Market Intelligence:** global equity indices, major FX pairs, US Treasury yield indices, selected bond ETF price proxies, commodity futures and an economic-calendar CSV import/template.
- **Advanced Equity Screener:** editable IDX / US ticker universe with daily change, RSI, moving-average trend, average share volume, P/E, forward P/E, P/B, market capitalization, margins, ROE and dividend yield filters; CSV export.
- **Equity Research:** company profile, annual / quarterly financial statements when supplied by Yahoo Finance, fundamental ratios, price history, moving averages, RSI, MACD, Bollinger Bands, and a configurable EPS × P/E valuation illustration.
- **Portfolio Analytics:** normalized asset weights, portfolio growth, benchmark comparison, annualized risk statistics, asset allocation, return contribution, correlation matrix, and a long-only Monte Carlo portfolio frontier.
- **Quant Research:** technical indicator matrix, multi-asset correlation, annualized and downside volatility, historical drawdown, VaR / CVaR, and moving-average strategy diagnostics.
- **Advanced Quant Research:** market/factor proxy regression, beta and alpha diagnostics, rolling volatility/beta, monthly return table, drawdown analysis, historical bootstrap Monte Carlo, and transaction-cost-aware moving-average strategy lab.
- **Workspace Layout:** Market Desk, Research Desk, Portfolio & Risk, and Macro Desk panel presets. Streamlit supports column-based arrangements, not native Qt-style free docking or arbitrary drag-resizing.
- **Backtesting:** configurable moving-average crossover, RSI mean-reversion, momentum breakout, and buy-and-hold strategies; transaction-cost assumption, benchmark comparison, equity curve, trade-event history, and risk metrics.

- **AI Research Desk:** source-grounded company/price snapshot with AI-generated structured research memo, risk/scenario framework and Markdown export.
- **AI Agents Workspace:** sequential Equity Analyst, Macro Strategist, News Analyst, Quant Risk Analyst and Investment Committee agents sharing a bounded source context.

## AI provider configuration

AI modules use a Groq-compatible Chat Completions endpoint. Configure `GROQ_API_KEY` in Streamlit Cloud Secrets (recommended); optional `GROQ_MODEL` and `GROQ_BASE_URL` override the default model and endpoint. A session-only API-key field is also available. No key is bundled in the repository. AI features remain unavailable until a valid provider key and model are configured.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

## Deploy

In Streamlit Community Cloud, select this repository, branch `streamlit-web-terminal`, and main file path `streamlit_app/app.py`. The root `requirements.txt` contains the web app dependencies.

## Data and model limitations

- Market and company data are requested from Yahoo Finance. AI summaries are model-generated and must be independently reviewed; the model is not a source of market data.
- News aggregation stores headlines and article links only. Google News RSS and GDELT coverage can vary by query, language and region; duplicates, syndication and timestamp inconsistencies are possible.
- Factor regression uses the user-selected benchmark and proxy tickers with ordinary least squares on overlapping daily returns. These are diagnostics, not a canonical multi-factor model.
- Monte Carlo uses historical bootstrap resampling and is not a forecast; it does not model regime changes or future shocks. Availability, coverage, delay, field definitions and historical depth depend on the provider and ticker.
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

- **News Aggregation & Intelligence** — combines headline discovery from Yahoo Finance, GDELT and Google News RSS; supports region/channel filters, source links, CSV export and optional AI briefing. Provider coverage, timestamps and availability vary.
- **Economic Dashboard** — retrieves annual country indicators from the public World Bank API (GDP growth, inflation, unemployment, current account, and savings). These are published annual observations, not live market data.
- **Derivatives & Fixed Income** — Black–Scholes–Merton European option price and Greeks, plus fixed-coupon bond price, duration, and convexity calculators. These are simplified analytical models, not a full QuantLib suite.
- **Paper Trading** — records simulated buy/sell orders against the latest available Yahoo Finance close, tracks cash and positions, and exports the session transaction history. It does not connect to a broker or execute real orders.

Paper Trading state is held in the Streamlit session and is not durable storage. The market-data provider may delay quotes. The app must not represent simulated orders, delayed prices, or annual macro observations as live execution or real-time data.

### Feature parity boundaries

The public Fincept open-source repository and Enterprise edition do not expose identical capabilities. This web adaptation implements selected research workflows using available public data providers. It does not claim parity for proprietary datasets, private Enterprise services, all 100+ native connectors, the full native Qt screen set, or live broker execution. Additional modules should be implemented only when a usable data source, API permission, and testable workflow are available.

## Extended feature-parity workspaces

The browser edition now includes additional workflows committed on the `streamlit-web-terminal` branch:

- **Corporate Finance & M&A:** DCF, trading comparables, simplified merger accretion/dilution, and LBO returns.
- **Derivatives Quant Suite:** Black–Scholes European options, Greeks, provider option-chain lookup, binomial pricing, and fixed-income calculators.
- **Quantitative Finance Suite:** zero-curve interpolation, discount factors, segment forwards, bond cash flows, duration and DV01.
- **Event & Corporate Calendar:** provider-returned earnings dates, dividends and splits, plus CSV calendar import.
- **Algo Strategy Lab / Trade Visualizer:** configurable long/cash moving-average paper backtest, benchmark comparison and signal history; no broker order routing.
- **Crypto & Digital Assets:** Yahoo Finance digital-asset price, volatility, drawdown and correlation research; no exchange trading or wallet operations.
- **Geopolitics & Maritime Intelligence:** GDELT open-news search for maritime and geopolitical themes; no AIS vessel positions or verified threat intelligence.
- **Portfolio Optimization Lab:** constrained long-only Monte Carlo candidate search using historical returns.
- **Private Markets PE/VC:** fund cash-flow XIRR, DPI/RVPI/TVPI, financing dilution and simplified exit waterfall.
- **Data Mapping Studio / Research Report Builder:** CSV field mapping, structural validation, descriptive statistics and Markdown report export.
- **Native Data Connectors (204):** catalog-driven runner for the 204 connector definitions bundled in `fincept-qt/resources/data_connectors.json`. It invokes catalog-listed Python connector scripts only. Individual connectors may require packages, credentials, or APIs unavailable in the Streamlit Cloud runtime; failed connectors report their error rather than substituting synthetic data.

### Native desktop versus browser parity

The repository also contains the original `fincept-qt/` C++20 / Qt6 desktop source tree. That is the native Fincept application and remains separate from `streamlit_app/`. The Streamlit edition is not a pixel-identical port of the Qt interface and does not reproduce native dockable panels, the full desktop event loop, all broker/exchange daemons, Solana wallet functions, every analytics CLI, every MCP server, or proprietary/Enterprise services. The 204-entry connector catalog is available in the browser edition, but connector runtime success depends on each script's platform and dependencies. Do not treat a catalog entry as proof that every provider is operational.

- **Native Fincept Backtesting:** the browser interface now calls the repository's original `fincept_provider.py` and its QCAlgorithm-compatible Fincept bar-loop engine. It loads the native strategy registry, exposes registered strategy parameters, and runs historical simulations with configurable symbols, dates, capital, commission, slippage, benchmark and fill timing. Strategy availability depends on the packages installed in the web runtime. The adapter is research-only and does not route live orders.
- **Native AI Quant Lab:** calls the original `Analytics/quant_analytics_cli.py` for trend, stationarity, ARIMA, forecasting, supervised / unsupervised learning, model evaluation, resampling and data validation on provider-returned price history. Optional scientific Python dependencies may not be installed in every web runtime.



- **Native Fixed-Income Analytics:** command-catalog-driven access to the original Fincept `Analytics/fixedIncome/cli.py`, including bond pricing, YTM/YTC/YTW, duration, convexity, DV01, curve bootstrapping/interpolation, credit, structured products, floating-rate instruments, sovereign analytics and portfolio calculations. The interface passes JSON parameters to the source CLI and exposes its returned results; command coverage and successful execution depend on the installed runtime dependencies and supplied market conventions.


- **Native Statistical & Econometric Workbench:** direct command adapter to the original `Analytics/statsmodels_cli.py` for ARIMA/SARIMAX, stationarity and autocorrelation tests, OLS/GLM/logit, regression diagnostics, hypothesis tests, power analysis, PCA, KDE and LOWESS. Optional scientific dependencies must be installed in the runtime.
- **Native Alternative Investments:** direct adapter to `Analytics/alternateInvestment/cli.py` across digital assets, hedge funds, natural resources, private capital, real estate/REITs, performance and risk, inflation-protected and high-yield bonds, preferred/convertible securities, annuities, managed futures, market-neutral funds, asset location, covered calls, SRI, leveraged funds and structured products. Inputs are supplied by the user; this adapter does not invent market data.
