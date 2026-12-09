
## Trading (paper only)

Merged from wsb-trader (#90). Alpaca PAPER account. One manual paper-order endpoint (small capped market buys, one per click); everything else is read-only. The auto-trade loop is OFF.
Env: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (paper keys), optional `AUTO_TRADE_LOOP` (leave off). The UI is at `/trading`.

```bash
curl -b trending_session=... https://trending.izdrail.com/api/v2/trading/status
curl ... '/api/v2/trading/bars?symbol=SPY&range=1M'     # 1D 1W 1M 1Y 5Y, with SMA/RSI
curl ... /api/v2/trading/signals                         # attention signals, not advice
curl ... /api/v2/trading/mentions/history?symbol=NVDA
curl -X POST ... /api/v2/trading/ai                      # starts the text-only AI desk; GET same path for the result
python -m app.trading.import_history /path/to/market-history.sqlite   # idempotent import of wsb-trader history
```
