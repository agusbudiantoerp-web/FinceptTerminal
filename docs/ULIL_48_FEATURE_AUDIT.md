# ULIL Terminal — Audit Baseline 48 Fitur

**Branch:** `streamlit-web-terminal`  
**Audit code commit:** `03a3cb95465758400d5d8cdd6cd2c6dd5826fd5a`  
**Tanggal audit:** 16 Desember 2026

## Ruang lingkup

Target 48 adalah 48 komponen upstream yang dipetakan melalui `WEB_ROUTES` di `streamlit_app/parity.py`. Katalog referensi upstream yang lebih luas memuat 191 komponen; audit ini tidak mengklaim paritas penuh atas seluruh 191 komponen desktop.

## Hasil pemeriksaan awal

- Komponen target: **48**
- Memiliki catatan implementasi lokal: **48/48**
- Pemetaan route workspace valid: **48/48**
- Status register lokal: **47 Parsial, 1 Implemented**
- Status **Tested**: belum diberikan secara massal; perlu bukti uji penerimaan per fitur.
- Route/handler acceptance contract: **48/48 lulus** pada commit `3ea55ce`.
- Peta bukti acceptance fungsional: **48/48 fitur** memiliki satu atau lebih referensi file tes dalam `streamlit_app/feature_acceptance_matrix.json`; referensi ini mencakup tes spesifik maupun tes bersama yang relevan dan bukan sertifikasi paritas desktop.
- Semua tes yang dirujuk dijalankan sebagai bagian dari regression suite pada commit audit terbaru. Status Tested tetap diberikan konservatif per fitur setelah review cakupan workflow, bukan otomatis dari keberadaan file.
- Status **Verified**: **0/48**.

Lulusnya tes navigasi hanya membuktikan route terdaftar dan diarahkan ke handler. Itu bukan bukti bahwa setiap workflow fitur setara dengan perilaku desktop Fincept. Karena itu tidak ada status yang dinaikkan menjadi Tested atau Verified hanya karena menu tersedia atau suite umum lulus.

## Register fitur

| ID | Fitur upstream | Workspace ULIL | Status register | Sertifikasi fungsional |
|---|---|---|---|---|
| dashboard | Dashboard | Advanced Market Monitor | Parsial | Belum tersertifikasi end-to-end |
| markets | Markets | Advanced Market Monitor · Global Market Intelligence | Parsial | Belum tersertifikasi end-to-end |
| watchlist | Watchlist | Advanced Market Monitor | Parsial | Belum tersertifikasi end-to-end |
| news | News | News Aggregation | Parsial | Belum tersertifikasi end-to-end |
| crypto_center | Crypto Center | Crypto & Digital Assets | Parsial | Belum tersertifikasi end-to-end |
| crypto_trading | Crypto Trading | Crypto Trading | Parsial | Belum tersertifikasi end-to-end |
| equity_trading | Equity Trading | Equity Trading | Parsial | Belum tersertifikasi end-to-end |
| algo_trading | Algo Trading | Algo Strategy Lab | Parsial | Belum tersertifikasi end-to-end |
| backtesting | Backtesting | Backtesting · Native Fincept Backtesting | Parsial | Belum tersertifikasi end-to-end |
| trade_viz | Trade Viz | Trade Visualizer | Parsial | Belum tersertifikasi end-to-end |
| portfolio | Portfolio | Portfolio Analytics · Portfolio Optimization Lab | Parsial | Belum tersertifikasi end-to-end |
| equity_research | Equity Research | Equity Research | Parsial | Belum tersertifikasi end-to-end |
| screener | Screener | Advanced Equity Screener | Parsial | Belum tersertifikasi end-to-end |
| calendars | Calendars | Event & Corporate Calendar | Parsial | Belum tersertifikasi end-to-end |
| derivatives | Derivatives | Derivatives & Fixed Income · Derivatives Quant Suite | Parsial | Belum tersertifikasi end-to-end |
| fno | F&O | Native Options & Volatility Analytics | Parsial | Belum tersertifikasi end-to-end |
| surface_analytics | Surface Analytics | Native Options & Volatility Analytics · Native Gamma Exposure & OI | Parsial | Belum tersertifikasi end-to-end |
| ma_analytics | M&A Analytics | Corporate Finance & M&A · Native M&A Deal Structuring | Parsial | Belum tersertifikasi end-to-end |
| alt_investments | Alt. Investments | Native Alternative Investments · Private Markets PE VC | Parsial | Belum tersertifikasi end-to-end |
| quantlib | QuantLib Suite | Quantitative Finance Suite | Parsial | Belum tersertifikasi end-to-end |
| ai_quant_lab | AI Quant Lab | Native AI Quant Lab · Advanced Quant Research | Parsial | Belum tersertifikasi end-to-end |
| alpha_arena | Alpha Arena | Alpha Arena | Parsial | Belum tersertifikasi end-to-end |
| agent_config | Agent Config | AI Agents | Implemented | Belum tersertifikasi end-to-end |
| agent_workbench | Agent Workbench | AI Agents | Parsial | Belum tersertifikasi end-to-end |
| mcp_servers | MCP Servers | MCP Servers | Parsial | Belum tersertifikasi end-to-end |
| ai_chat | AI Chat | AI Research Desk | Parsial | Belum tersertifikasi end-to-end |
| economics | Economics | Economic Dashboard | Parsial | Belum tersertifikasi end-to-end |
| dbnomics | DBnomics | DBnomics Economic Data | Parsial | Belum tersertifikasi end-to-end |
| akshare | AkShare Data | AkShare China Data | Parsial | Belum tersertifikasi end-to-end |
| asia_markets | Asia Markets | Asia-Pacific Markets | Parsial | Belum tersertifikasi end-to-end |
| geopolitics | Geopolitics | Geopolitics & Maritime | Parsial | Belum tersertifikasi end-to-end |
| gov_data | Government Data | Government Open Data | Parsial | Belum tersertifikasi end-to-end |
| maritime | Maritime | Geopolitics & Maritime | Parsial | Belum tersertifikasi end-to-end |
| polymarket | Prediction Markets | Prediction Markets | Parsial | Belum tersertifikasi end-to-end |
| relationship_map | Relationship Map | Relationship Map | Parsial | Belum tersertifikasi end-to-end |
| node_editor | Node Editor | Visual Node Editor | Parsial | Belum tersertifikasi end-to-end |
| code_editor | Code Editor | Code Editor | Parsial | Belum tersertifikasi end-to-end |
| excel | Excel | Excel Workbench | Parsial | Belum tersertifikasi end-to-end |
| report_builder | Report Builder | Research Report Builder | Parsial | Belum tersertifikasi end-to-end |
| data_sources | Data Sources | Data Sources & Connectors · Native Data Connectors (204) | Parsial | Belum tersertifikasi end-to-end |
| data_mapping | Data Mapping | Data Mapping Studio | Parsial | Belum tersertifikasi end-to-end |
| file_manager | File Manager | File Manager | Parsial | Belum tersertifikasi end-to-end |
| notes | Notes | Terminal Notes & Settings | Parsial | Belum tersertifikasi end-to-end |
| profile | Profile | Profile | Parsial | Belum tersertifikasi end-to-end |
| settings | Settings | Terminal Notes & Settings | Parsial | Belum tersertifikasi end-to-end |
| support | Support | Support | Parsial | Belum tersertifikasi end-to-end |
| docs | Docs | Terminal Documentation | Parsial | Belum tersertifikasi end-to-end |
| about | About | About ULIL Terminal | Parsial | Belum tersertifikasi end-to-end |

## Bukti eksekusi terbaru

Pada commit kode `03a3cb9`:
- Regression Suite: **2.442 passed, 489 subtests passed, 0 failed** (64 warnings).
- Streamlit Terminal Smoke Test: **success**.
- Market Data Hub Tests: **success**.
- Acceptance contract route/handler: 48/48 lulus; matrix acceptance fungsional memetakan seluruh 48 fitur ke bukti tes.
- Provider guardrails: 7 tes lulus untuk batas Yahoo Finance dan pengamanan endpoint Groq, termasuk larangan truncation diam-diam saat ticker melebihi batas.
- Acceptance Crypto, AkShare-compatible China Data, Node Editor, SQL Code Editor, File Manager, Profile, Notes, Support, Documentation dan About ditambahkan; validasi provider Binance/Eastmoney dan alur sesi diuji secara terisolasi.
- Deployment publik: **belum terverifikasi**. Pemeriksaan URL Streamlit Cloud tidak dapat dijangkau dari lingkungan pemeriksaan ini; CI smoke test bukan bukti deployment Cloud.

Peringatan pytest (64) tetap dicatat dan perlu ditinjau terpisah; tidak ada test failure pada run tersebut.

## Audit fungsional per kelompok (16 Desember 2026)

Peta bukti per fitur: `streamlit_app/feature_acceptance_matrix.json`. Lima kelompok:
- Markets
- Trading
- Portfolio & Risk
- Research & Intelligence
- Data & Workspace

Perbaikan yang baru diuji:
- Binance Crypto snapshot dan order book: payload, level harga/kuantitas, crossed book, batas depth, simbol, dan redirect divalidasi.
- Paper trading: input numerik boolean ditolak dan harga fill limit tidak melampaui batas order.
- Eastmoney/AkShare-compatible: page size, sort field, struktur payload, numeric non-finite, dan redirect divalidasi. Implementasi memakai endpoint Eastmoney langsung; bukan paket Python AkShare.
- Node Editor: urutan transformasi, validasi node, nilai filter non-finite, dan immutability sumber.
- SQL Code Editor: SELECT/CTE diizinkan; mutasi dan multi-statement ditolak.
- File Manager: nama file dibatasi ke basename dan ZIP mempertahankan isi file.
- Profile, Notes, Support, Documentation, About: validasi payload sesi, batas ukuran, ekspor UTF-8, laporan reproduksi, dan disclaimer konten.

Keterbatasan yang masih eksplisit:
- Crypto, equity, dan market-feed workflows tetap bergantung pada endpoint publik/provider; bukan feed exchange terjamin atau koneksi broker privat.
- Profile, notes, dan file workspace di deployment ini bersifat session-scoped, bukan penyimpanan akun permanen.
- UI static seperti Documentation/About diuji pada konten disclaimer, bukan sebagai pengganti uji browser visual.
- Status Verified tidak dinaikkan sampai uji penerimaan perilaku tiap fitur dan deployment publik dapat dibuktikan.

## Gerbang bukti

1. **Route:** `streamlit_app/tests/test_parity_inventory.py`, `test_navigation_route_coverage.py`, dan `test_terminal_route_integrity.py`.
2. **MCP → Data Mapping → Agent:** `test_mcp_data_mapping_agent_e2e.py` dan `test_mcp_result_handoff.py`.
3. **Excel → Report Builder:** `test_excel_report_lineage_e2e.py` dan `test_report_builder.py`.
4. **Lima jalur sekaligus:** `test_five_lane_workflow_e2e.py` menguji aliran tervalidasi MCP → Data Mapping → Excel → Report Builder → Agent Workbench, termasuk fingerprint, lineage, bounded preview, dan perlindungan data sumber.
5. **Gerbang repository:** `.github/workflows/ulil-terminal-regression.yml` menjalankan compileall, unittest module suite, dan pytest penuh pada `streamlit_app/tests` serta `tests`; smoke test dan workflow khusus tetap diperiksa terpisah.

## Aturan peningkatan status

- **Belum dibuat:** fungsi utama belum tersedia.
- **Parsial:** hanya sebagian workflow atau cakupan terbatas.
- **Implemented:** fungsi utama tersedia, belum memenuhi seluruh bukti pengujian.
- **Tested:** acceptance test fitur yang relevan lulus pada commit yang sama.
- **Verified:** acceptance test, integrasi, regresi repository, kompatibilitas, dan smoke test lulus pada commit yang sama; deployment juga diverifikasi bila rilis memerlukan deployment.

Status pada tabel ini adalah baseline konservatif dari register saat ini, bukan sertifikat final. Setiap perubahan status wajib disertai referensi tes/commit dan bukti yang dapat diulang.
