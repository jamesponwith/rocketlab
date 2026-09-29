#!/bin/bash
cd "$(dirname "$0")/.."
.venv/bin/python scripts/run_trades.py all > results/trade_log.txt 2>&1
cd scripts && ../.venv/bin/python rde_breakeven.py > ../results/rde_log.txt 2>&1
echo ALLDONE >> ../results/trade_log.txt
