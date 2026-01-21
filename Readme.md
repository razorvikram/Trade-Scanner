# Trade Scanner — Robust Swing Trade Scanner (PyQt6)

Trade Scanner is a Python-based desktop application built for **reliable swing trade screening (1D timeframe)** with multi-method validation.  
It scans a large universe of instruments, applies trend + indicator confirmation logic, and ranks trade candidates using a composite **Reliability Score (1–10)**.

---

## Login Password

Default password:
```txt
VIK132ram

Features

Daily swing scanning (1D timeframe)

Bulls / Bears candidates with strict trend validation

Reversals detection (1D and 4H)

Reliability Score (1–10) with weighted confirmation logic

Color-coded volume, volatility, reliability scores

CSV + HTML report generation
Tech Stack

Python, PyQt6, pandas, numpy, ccxt, TA-Lib

Setup
Install dependencies
pip install -r requirements.txt

Run
python market_gui.py
