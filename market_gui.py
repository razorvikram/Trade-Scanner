"""
Vikram's Trade Scanner — Robust Swing Trade Scanner (PyQt6)
- Focused on reliable swing trades (1D analysis) with multi-method validation
- Adds composite Reliability Score (1-10) combining price-action, indicators, volume, volatility, multi-timeframe and pattern confirmation
- Color-coded Volume Score, Volatility Score, and Reliability Score
- Reversal entries require trend-context validation
- Sets application and window icon so taskbar shows the icon (use when packaging with auto-py-to-exe)

Save as: market_gui.py
Run: python market_gui.py

Requires: pip install PyQt6 pandas numpy ccxt talib tqdm
"""
from __future__ import annotations
import sys
import os
import webbrowser
import traceback
import time
from typing import List, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets
import pandas as pd
import numpy as np
import ccxt
import talib

# Icon provided in container: /mnt/data/computer.ico
ICON_PATH = os.path.join(os.path.dirname(__file__), "assets", "computer.ico")

# --------- Config ---------
APP_NAME = "Vikram's Trade Scanner"
QUOTE = "USDT"
MIN_24H_QUOTE_VOL = 2_000_000  # liquidity cutoff
CANDLE_LIMIT = 600
PAGE_SIZE = 20
OUT_DIR = "market_analysis_output"
SLEEP_BETWEEN = 0.12
os.makedirs(OUT_DIR, exist_ok=True)

# thresholds
VOL_STRONG = 3_000_000
VOL_MODERATE = 1_500_000
VOLAT_LOW = 1.5
VOLAT_MOD = 3.0
ADX_THRESHOLD = 25.0
EMA_FAST = 50
EMA_SLOW = 200

# weighting for reliability score (sum to 1.0)
WEIGHTS = {
    'trend_agreement': 0.30,
    'volume': 0.15,
    'volatility': 0.10,
    'multi_timeframe': 0.20,
    'pattern_confirmation': 0.15,
    'liquidity': 0.10,
}

# ---------- Helpers ----------
def binance_market_link(symbol: str, market_type: str = 'auto') -> str:
    """
    Generate Binance market link based on symbol format
    market_type: 'spot', 'futures', or 'auto' (default - detects from symbol)
    """
    # Auto-detect market type if not specified
    if market_type == 'auto':
        if ':USDT' in symbol:
            market_type = 'futures'
        else:
            market_type = 'spot'
    
    if market_type.lower() == 'futures':
        # For futures: remove slash and :USDT suffix
        if ':USDT' in symbol:
            # Handle symbols like ETH/USDT:USDT -> ETHUSDT
            base_symbol = symbol.split('/')[0]
            sym = base_symbol + 'USDT'
        else:
            # Handle symbols like ETH/USDT -> ETHUSDT
            sym = symbol.replace('/', '')
        return f"https://www.binance.com/en/futures/{sym}"
    else:
        # For spot: replace slash with underscore, remove :USDT suffix if present
        if ':USDT' in symbol:
            # Handle symbols like ETH/USDT:USDT -> ETH_USDT
            clean_symbol = symbol.replace(':USDT', '')
            sym = clean_symbol.replace('/', '_')
        else:
            # Handle symbols like ETH/USDT -> ETH_USDT
            sym = symbol.replace('/', '_')
        return f"https://www.binance.com/en/trade/{sym}?type=spot"

def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


def fetch_quote_volume(exchange: ccxt.Exchange, symbol: str) -> float:
    try:
        t = exchange.fetch_ticker(symbol)
        for k in ('quoteVolume','quoteVolume24h','quoteVol'):
            if k in t and t[k] is not None:
                return float(t[k])
        info = t.get('info', {}) or {}
        qv = info.get('quoteVolume') or info.get('quoteVolume24h')
        return float(qv) if qv is not None else 0.0
    except Exception:
        return 0.0


def fetch_ohlcv(exchange: ccxt.Exchange, symbol: str, timeframe: str = "1d", limit: int = CANDLE_LIMIT):
    try:
        raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw:
            return None
        df = pd.DataFrame(raw, columns=['timestamp','open','high','low','close','volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        return df
    except Exception:
        return None


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    c = df['close'].astype(float).values
    h = df['high'].astype(float).values
    l = df['low'].astype(float).values
    try:
        df['EMA50'] = talib.EMA(c, timeperiod=EMA_FAST)
        df['EMA200'] = talib.EMA(c, timeperiod=EMA_SLOW)
        macd, signal, hist = talib.MACD(c, fastperiod=12, slowperiod=26, signalperiod=9)
        df['MACD'] = macd
        df['MACD_SIGNAL'] = signal
        df['MACD_HIST'] = hist
        df['RSI'] = talib.RSI(c, timeperiod=14)
        atr = talib.ATR(h, l, c, timeperiod=14)
        with np.errstate(divide='ignore', invalid='ignore'):
            df['ATR_PCT'] = (atr / c) * 100
        df['ADX'] = talib.ADX(h, l, c, timeperiod=14)
        df['PLUS_DI'] = talib.PLUS_DI(h, l, c, timeperiod=14)
        df['MINUS_DI'] = talib.MINUS_DI(h, l, c, timeperiod=14)
    except Exception:
        pass
    return df

# ---------- Trend & Pattern ----------

def price_action_trend(df: pd.DataFrame, lookback_bars: int = 90, min_swings: int = 4) -> str:
    if df is None or df.empty:
        return 'CHOPPY'
    close = df['close'].astype(float).values
    n = min(len(close), lookback_bars)
    if n < 6:
        return 'CHOPPY'
    seq = close[-n:]
    peaks = []
    troughs = []
    for i in range(1, len(seq)-1):
        if seq[i] > seq[i-1] and seq[i] > seq[i+1]:
            peaks.append(seq[i])
        if seq[i] < seq[i-1] and seq[i] < seq[i+1]:
            troughs.append(seq[i])
    swings = peaks + troughs
    if len(swings) < min_swings:
        return 'CHOPPY'
    # compare recent structure
    # simple heuristic: count higher highs/lows vs lower highs/lows
    hh = 0
    ll = 0
    for i in range(2, len(seq)):
        if seq[i] > seq[i-2]:
            hh += 1
        if seq[i] < seq[i-2]:
            ll += 1
    if hh > ll and hh >= (len(seq)//4):
        return 'UP'
    if ll > hh and ll >= (len(seq)//4):
        return 'DOWN'
    return 'CHOPPY'


def indicator_trend(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return 'CHOPPY'
    last = df.iloc[-1]
    ema50 = safe_float(last.get('EMA50'))
    ema200 = safe_float(last.get('EMA200'))
    adx = safe_float(last.get('ADX', 0))
    if np.isnan(ema50) or np.isnan(ema200):
        return 'CHOPPY'
    if adx < ADX_THRESHOLD:
        return 'CHOPPY'
    if ema50 > ema200:
        return 'UP'
    if ema50 < ema200:
        return 'DOWN'
    return 'CHOPPY'


def combined_trend(df_daily: pd.DataFrame) -> str:
    pa = price_action_trend(df_daily)
    ind = indicator_trend(df_daily)
    if pa == ind and pa in ('UP','DOWN'):
        return pa
    # require indicator not contradicting price action
    if ind == 'UP' and pa != 'DOWN':
        return 'UP'
    if ind == 'DOWN' and pa != 'UP':
        return 'DOWN'
    return 'CHOPPY'


def detect_patterns_last_bar(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    bull_hits = []
    bear_hits = []
    if df is None or df.empty:
        return bull_hits, bear_hits
    o = df['open'].astype(float).values
    h = df['high'].astype(float).values
    l = df['low'].astype(float).values
    c = df['close'].astype(float).values
    patterns = {
        'HAMMER': talib.CDLHAMMER,
        'INVERTED_HAMMER': talib.CDLINVERTEDHAMMER,
        'BULL_ENGULF': talib.CDLENGULFING,
        'SHOOTING_STAR': talib.CDLSHOOTINGSTAR,
        'BEAR_ENGULF': talib.CDLENGULFING,
        'MORNING_STAR': talib.CDLMORNINGSTAR,
        'EVENING_STAR': talib.CDLEVENINGSTAR,
    }
    for name, func in patterns.items():
        try:
            out = func(o, h, l, c)
            if len(out) and out[-1] != 0:
                if name in ['HAMMER','INVERTED_HAMMER','BULL_ENGULF','MORNING_STAR']:
                    bull_hits.append(name)
                else:
                    bear_hits.append(name)
        except Exception:
            continue
    return bull_hits, bear_hits

# Extra pattern confirmation: RSI divergence or MACD crossover

def confirm_pattern_with_indicators(df_daily: pd.DataFrame, pattern_type: str) -> bool:
    # simple confirmations: for bullish pattern expect RSI rising from oversold zone or MACD crossover
    if df_daily is None or df_daily.empty:
        return False
    last = df_daily.iloc[-5:]
    try:
        rsi = last['RSI'].dropna()
        macd = last['MACD'].dropna()
        macd_sig = last['MACD_SIGNAL'].dropna()
    except Exception:
        return False
    # bullish confirmation
    if pattern_type == 'BULL':
        # RSI recent slope positive
        if len(rsi) >= 3 and rsi.iloc[-1] > rsi.iloc[0]:
            return True
        # MACD crossover
        if len(macd) >= 2 and macd.iloc[-1] > macd_sig.iloc[-1] and macd.iloc[-2] <= macd_sig.iloc[-2]:
            return True
    else:
        if len(rsi) >= 3 and rsi.iloc[-1] < rsi.iloc[0]:
            return True
        if len(macd) >= 2 and macd.iloc[-1] < macd_sig.iloc[-1] and macd.iloc[-2] >= macd_sig.iloc[-2]:
            return True
    return False

# ---------- Scoring ----------

def volume_score(vol: float) -> int:
    # normalize to 1-10 scale
    if vol <= 0:
        return 1
    if vol >= VOL_STRONG:
        return 10
    if vol >= VOL_MODERATE:
        return 7
    # scale between 1 and 6
    return max(1, int(1 + (vol / VOL_MODERATE) * 5))


def volatility_score(atr_pct: float) -> int:
    # ideal ATR% ~ 0.5% - 5% for swing candidates. Map lower-to-moderate => higher score
    if np.isnan(atr_pct):
        return 5
    if atr_pct <= VOLAT_LOW:
        return 8
    if atr_pct <= VOLAT_MOD:
        return 7
    if atr_pct <= 8:
        return 4
    return 2


def liquidity_score(vol: float) -> int:
    if vol >= VOL_STRONG:
        return 10
    if vol >= VOL_MODERATE:
        return 7
    return 3


def trend_agreement_score(pa: str, ind: str) -> int:
    # if both agree strongly -> 10, if one says trend and other choppy -> 6, else low
    if pa == ind and pa in ('UP','DOWN'):
        return 10
    if ind in ('UP','DOWN') and pa != ('UP' if ind=='DOWN' else 'DOWN'):
        return 6
    return 2


def multi_timeframe_score(daily_trend: str, weekly_trend: str) -> int:
    if daily_trend == weekly_trend and daily_trend in ('UP','DOWN'):
        return 10
    if daily_trend in ('UP','DOWN') and weekly_trend == 'CHOPPY':
        return 7
    return 3


def pattern_confirmation_score(confirmed: bool) -> int:
    return 10 if confirmed else 2


def compute_reliability(row) -> int:
    # row contains: pa_trend, ind_trend, vol, atr_pct, weekly_trend, pattern_confirmed
    pa = row.get('pa_trend', 'CHOPPY')
    ind = row.get('ind_trend', 'CHOPPY')
    vol = safe_float(row.get('vol', 0))
    atr = safe_float(row.get('atr_pct', np.nan))
    weekly = row.get('weekly_trend', 'CHOPPY')
    confirmed = bool(row.get('pattern_confirmed', False))

    tscore = trend_agreement_score(pa, ind)
    vscore = volume_score(vol)
    volex = volatility_score(atr)
    mtscore = multi_timeframe_score(ind if ind!='CHOPPY' else pa, weekly)
    pscore = pattern_confirmation_score(confirmed)
    lscore = liquidity_score(vol)

    # normalized each 1-10, apply weights
    total = (
        WEIGHTS['trend_agreement'] * (tscore/10) +
        WEIGHTS['volume'] * (vscore/10) +
        WEIGHTS['volatility'] * (volex/10) +
        WEIGHTS['multi_timeframe'] * (mtscore/10) +
        WEIGHTS['pattern_confirmation'] * (pscore/10) +
        WEIGHTS['liquidity'] * (lscore/10)
    )
    # map to 1-10
    score = int(round(total * 10))
    return max(1, min(10, score))

def write_html_report_split(df_universe, df_rev1d, df_rev4h, output_dir, filename):
    """Write HTML report with Bulls/Bears and Reversals sections"""
    try:
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Vikram's Trade Scanner Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; background-color: #0b0b0b; color: #e6eef8; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #333; padding: 8px; text-align: left; }}
                th {{ background-color: #111214; }}
                .bull {{ background-color: #1a4d1a; }}
                .bear {{ background-color: #4d1a1a; }}
                .high-vol {{ background-color: #1c781c; }}
                .med-vol {{ background-color: #c8aa1e; }}
                .low-vol {{ background-color: #a01e1e; }}
            </style>
        </head>
        <body>
            <h1>Vikram's Trade Scanner Report</h1>
            
            <h2>Bulls (Daily Swing Candidates)</h2>
            <table>
                <tr><th>Symbol</th><th>Volume</th><th>ATR%</th><th>Reliability</th><th>Trend</th></tr>
        """
        
        if not df_universe.empty:
            bulls = df_universe[df_universe['label'] == 'BULL']
            for _, row in bulls.iterrows():
                vol_class = 'high-vol' if row['vol'] >= VOL_STRONG else 'med-vol' if row['vol'] >= VOL_MODERATE else 'low-vol'
                html_content += f"""
                <tr class="bull {vol_class}">
                    <td>{row['symbol']}</td>
                    <td>{row['vol']/1_000_000:.2f}M</td>
                    <td>{row['atr_pct']:.2f}%</td>
                    <td>{row['reliability']}</td>
                    <td>{row['pa_trend']}/{row['ind_trend']}</td>
                </tr>
                """
        
        html_content += """
            </table>
            
            <h2>Bears (Daily Swing Candidates)</h2>
            <table>
                <tr><th>Symbol</th><th>Volume</th><th>ATR%</th><th>Reliability</th><th>Trend</th></tr>
        """
        
        if not df_universe.empty:
            bears = df_universe[df_universe['label'] == 'BEAR']
            for _, row in bears.iterrows():
                vol_class = 'high-vol' if row['vol'] >= VOL_STRONG else 'med-vol' if row['vol'] >= VOL_MODERATE else 'low-vol'
                html_content += f"""
                <tr class="bear {vol_class}">
                    <td>{row['symbol']}</td>
                    <td>{row['vol']/1_000_000:.2f}M</td>
                    <td>{row['atr_pct']:.2f}%</td>
                    <td>{row['reliability']}</td>
                    <td>{row['pa_trend']}/{row['ind_trend']}</td>
                </tr>
                """
        
        html_content += """
            </table>
            
            <h2>Reversals - 1D</h2>
            <table>
                <tr><th>Symbol</th><th>Type</th><th>Patterns</th><th>Volume</th><th>ATR%</th></tr>
        """
        
        if not df_rev1d.empty:
            for _, row in df_rev1d.iterrows():
                type_class = 'bull' if row['type'] == 'BULL' else 'bear'
                vol_class = 'high-vol' if row['vol'] >= VOL_STRONG else 'med-vol' if row['vol'] >= VOL_MODERATE else 'low-vol'
                html_content += f"""
                <tr class="{type_class} {vol_class}">
                    <td>{row['symbol']}</td>
                    <td>{row['type']}</td>
                    <td>{row['patterns']}</td>
                    <td>{row['vol']/1_000_000:.2f}M</td>
                    <td>{row['volat']:.2f}%</td>
                </tr>
                """
        
        html_content += """
            </table>
            
            <h2>Reversals - 4H</h2>
            <table>
                <tr><th>Symbol</th><th>Type</th><th>Patterns</th><th>Volume</th><th>ATR%</th></tr>
        """
        
        if not df_rev4h.empty:
            for _, row in df_rev4h.iterrows():
                type_class = 'bull' if row['type'] == 'BULL' else 'bear'
                vol_class = 'high-vol' if row['vol'] >= VOL_STRONG else 'med-vol' if row['vol'] >= VOL_MODERATE else 'low-vol'
                html_content += f"""
                <tr class="{type_class} {vol_class}">
                    <td>{row['symbol']}</td>
                    <td>{row['type']}</td>
                    <td>{row['patterns']}</td>
                    <td>{row['vol']/1_000_000:.2f}M</td>
                    <td>{row['volat']:.2f}%</td>
                </tr>
                """
        
        html_content += """
            </table>
        </body>
        </html>
        """
        
        with open(os.path.join(output_dir, filename), 'w', encoding='utf-8') as f:
            f.write(html_content)
            
    except Exception as e:
        print(f"Error writing HTML report: {e}")

# ---------- Analyzer Thread ----------
class AnalyzerThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int)
    finished = QtCore.pyqtSignal(object, object, object)

    def run(self):
        try:
            ex = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'spot'}})
            symbols = [s for s, m in ex.load_markets().items() if s.endswith('/'+QUOTE) or m.get('quote') == QUOTE]
            total = len(symbols)
            universe = []
            rev1d = []
            rev4h = []
            idx = 0
            for sym in symbols:
                idx += 1
                self.progress.emit(idx, total)
                try:
                    vol = fetch_quote_volume(ex, sym)
                    if vol < MIN_24H_QUOTE_VOL:
                        time.sleep(SLEEP_BETWEEN)
                        continue
                    df1d = fetch_ohlcv(ex, sym, '1d')
                    if df1d is None or df1d.empty:
                        time.sleep(SLEEP_BETWEEN)
                        continue
                    df1d = enrich(df1d)
                    df4h = fetch_ohlcv(ex, sym, '4h')
                    if df4h is not None and not df4h.empty:
                        df4h = enrich(df4h)

                    pa = price_action_trend(df1d)
                    ind = indicator_trend(df1d)
                    weekly = 'CHOPPY'
                    try:
                        dfw = fetch_ohlcv(ex, sym, '1w', limit=60)
                        if dfw is not None:
                            dfw = enrich(dfw)
                            weekly = combined_trend(dfw)
                    except Exception:
                        weekly = 'CHOPPY'

                    # compute ATR pct from last daily
                    atr_pct = safe_float(df1d.iloc[-1].get('ATR_PCT', np.nan))

                    # detect patterns
                    b1, r1 = detect_patterns_last_bar(df1d)
                    b4, r4 = ([],[])
                    if df4h is not None and not df4h.empty:
                        b4, r4 = detect_patterns_last_bar(df4h)

                    # pattern confirmation
                    confirmed_b = False
                    confirmed_r = False
                    if b1:
                        confirmed_b = confirm_pattern_with_indicators(df1d, 'BULL')
                    if r1:
                        confirmed_r = confirm_pattern_with_indicators(df1d, 'BEAR')

                    # composite reliability base row
                    base = {
                        'symbol': sym,
                        'vol': vol,
                        'atr_pct': atr_pct,
                        'pa_trend': pa,
                        'ind_trend': ind,
                        'weekly_trend': weekly,
                    }

                    # Bull/Bear strict inclusion: require both price-action and indicator to agree
                    if pa == 'UP' and ind == 'UP' and ind != 'CHOPPY':
                        base['label'] = 'BULL'
                        base['pattern_confirmed'] = confirmed_b
                        base['reasons'] = 'Daily trend confirmed'
                        base['reliability'] = compute_reliability(base)
                        universe.append(base.copy())
                    elif pa == 'DOWN' and ind == 'DOWN' and ind != 'CHOPPY':
                        base['label'] = 'BEAR'
                        base['pattern_confirmed'] = confirmed_r
                        base['reasons'] = 'Daily trend confirmed'
                        base['reliability'] = compute_reliability(base)
                        universe.append(base.copy())

                    # Reversals: 1D
                    if b1 and pa == 'DOWN' and confirmed_b:
                        rev1d.append({'symbol': sym, 'timeframe': '1D', 'type': 'BULL', 'patterns': ','.join(b1), 'vol': vol, 'volat': atr_pct, 'weekly_trend': weekly, 'pattern_confirmed': True})
                    if r1 and pa == 'UP' and confirmed_r:
                        rev1d.append({'symbol': sym, 'timeframe': '1D', 'type': 'BEAR', 'patterns': ','.join(r1), 'vol': vol, 'volat': atr_pct, 'weekly_trend': weekly, 'pattern_confirmed': True})

                    # Reversals: 4H validated against daily trend
                    if b4 and pa == 'DOWN':
                        # confirm with daily indicators
                        if confirm_pattern_with_indicators(df1d, 'BULL'):
                            rev4h.append({'symbol': sym, 'timeframe': '4H', 'type': 'BULL', 'patterns': ','.join(b4), 'vol': vol, 'volat': safe_float(df4h.iloc[-1].get('ATR_PCT', np.nan)), 'weekly_trend': weekly, 'pattern_confirmed': True})
                    if r4 and pa == 'UP':
                        if confirm_pattern_with_indicators(df1d, 'BEAR'):
                            rev4h.append({'symbol': sym, 'timeframe': '4H', 'type': 'BEAR', 'patterns': ','.join(r4), 'vol': vol, 'volat': safe_float(df4h.iloc[-1].get('ATR_PCT', np.nan)), 'weekly_trend': weekly, 'pattern_confirmed': True})

                    time.sleep(SLEEP_BETWEEN)
                except Exception:
                    time.sleep(SLEEP_BETWEEN)
                    continue

            df_universe = pd.DataFrame(universe)
            # ensure reliability column
            if not df_universe.empty:
                df_universe['reliability'] = df_universe.apply(lambda r: compute_reliability(r), axis=1)
            df_rev1d = pd.DataFrame(rev1d)
            df_rev4h = pd.DataFrame(rev4h)

            self.finished.emit(df_universe, df_rev1d, df_rev4h)
        except Exception:
            traceback.print_exc()
            self.finished.emit(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

class LoginDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Login - Vikram's Trade Scanner")
        self.setFixedSize(300, 150)
        self.setStyleSheet("""
            QWidget { background-color: #0b0b0b; color: #e6eef8; }
            QLineEdit { background-color: #1f1f1f; border: 1px solid #333; padding: 5px; }
            QPushButton { background-color: #1f1f1f; padding: 8px; border-radius: 4px; }
        """)
        
        layout = QtWidgets.QVBoxLayout()
        
        layout.addWidget(QtWidgets.QLabel("Enter Password:"))
        self.password_input = QtWidgets.QLineEdit()
        self.password_input.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self.password_input.returnPressed.connect(self.check_password)
        layout.addWidget(self.password_input)
        
        self.login_btn = QtWidgets.QPushButton("Login")
        self.login_btn.clicked.connect(self.check_password)
        layout.addWidget(self.login_btn)
        
        self.setLayout(layout)
        self.password_input.setFocus()
    
    def check_password(self):
        # Change this password to whatever you want
        correct_password = "VIK132ram"  # CHANGE THIS!
        
        if self.password_input.text() == correct_password:
            self.accept()
        else:
            QtWidgets.QMessageBox.warning(self, "Error", "Incorrect password!")
            self.password_input.clear()
            self.password_input.setFocus()

# ---------- Qt GUI ----------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        # set window & app icon so taskbar shows icon after packaging
        if os.path.exists(ICON_PATH):
            icon = QtGui.QIcon(ICON_PATH)
            self.setWindowIcon(icon)
            QtWidgets.QApplication.setWindowIcon(icon)

        self.resize(1400, 900)
        w = QtWidgets.QWidget()
        self.setCentralWidget(w)
        layout = QtWidgets.QVBoxLayout(w)

        ctrl = QtWidgets.QHBoxLayout()
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.start_analysis)
        self.progress_label = QtWidgets.QLabel("")
        ctrl.addWidget(self.refresh_btn)
        ctrl.addWidget(self.progress_label)
        ctrl.addStretch()
        layout.addLayout(ctrl)

        self.split_h = QtWidgets.QHBoxLayout()
        layout.addLayout(self.split_h)

        # Bulls
        self.bull_table = QtWidgets.QTableWidget()
        self.setup_table(self.bull_table, cols=["S.No","Symbol","Volume Score","Volatility Score","Reliability","Market"]) 
        bull_widget = QtWidgets.QWidget()
        bull_box = QtWidgets.QVBoxLayout(bull_widget)
        bull_box.addWidget(QtWidgets.QLabel("🐂 Bulls (Daily Swing Candidates)"))
        bull_box.addWidget(self.bull_table)
        bull_box.setContentsMargins(0, 0, 5, 0)  # Add right margin
        
        # Bears
        self.bear_table = QtWidgets.QTableWidget()
        self.setup_table(self.bear_table, cols=["S.No","Symbol","Volume Score","Volatility Score","Reliability","Market"]) 
        bear_widget = QtWidgets.QWidget()
        bear_box = QtWidgets.QVBoxLayout(bear_widget)
        bear_box.addWidget(QtWidgets.QLabel("🐻 Bears (Daily Swing Candidates)"))
        bear_box.addWidget(self.bear_table)
        bear_box.setContentsMargins(5, 0, 5, 0)  # Add left and right margins

        # Reversals
        rev_widget = QtWidgets.QWidget()
        rev_box = QtWidgets.QVBoxLayout(rev_widget)
        self.rev4h_table = QtWidgets.QTableWidget()
        self.setup_table(self.rev4h_table, cols=["S.No","Symbol","Tf","Type","Patterns","Volume Score","Volatility Score","Reliability","Market"], reversal=True)
        rev_box.addWidget(QtWidgets.QLabel("🔁 Reversals — 4H"))
        rev_box.addWidget(self.rev4h_table)
        self.rev1d_table = QtWidgets.QTableWidget()
        self.setup_table(self.rev1d_table, cols=["S.No","Symbol","Tf","Type","Patterns","Volume Score","Volatility Score","Reliability","Market"], reversal=True)
        rev_box.addWidget(QtWidgets.QLabel("🔁 Reversals — 1D"))
        rev_box.addWidget(self.rev1d_table)
        rev_box.setContentsMargins(5, 0, 0, 0)  # Add left margin

        # Add widgets to horizontal layout with proportional sizing
        self.split_h.addWidget(bull_widget, 2)   # Bulls get 2/7 of space
        self.split_h.addWidget(bear_widget, 2)   # Bears get 2/7 of space  
        self.split_h.addWidget(rev_widget, 3)    # Reversals get 3/7 of space

        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.set_dark_theme()

        self.df_bull = pd.DataFrame()
        self.df_bear = pd.DataFrame()
        self.df_rev1d = pd.DataFrame()
        self.df_rev4h = pd.DataFrame()

    def setup_table(self, table: QtWidgets.QTableWidget, cols: List[str], reversal: bool = False):
        table.setColumnCount(len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.verticalHeader().setVisible(False)
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        if reversal:
            table.cellClicked.connect(self.on_reversal_cell_clicked)
        else:
            table.cellClicked.connect(self.on_cell_clicked)
        
        # Column sizing strategy
        # Replace the entire column sizing loop with:
        for i in range(len(cols)):
            table.horizontalHeader().setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)

    def set_dark_theme(self):
        dark = """
        QWidget { background-color: #0b0b0b; color: #e6eef8; }
        QTableWidget { background-color: #0f0f10; alternate-background-color: #111318; }
        QHeaderView::section { background-color: #111214; color: #e6eef8; }
        QPushButton { background-color: #1f1f1f; color: #e6eef8; padding: 6px; border-radius: 6px; }
        QPushButton:hover { background-color: #2b2b2b; }
        QLabel { color: #c7d2e5; }
        QStatusBar { background-color: #070707; color: #9aa7bf; }        """
        self.setStyleSheet(dark)

    def start_analysis(self):
        self.refresh_btn.setEnabled(False)
        self.progress_label.setText("Starting...")
        self.thread = AnalyzerThread()
        self.thread.progress.connect(self.on_progress)
        self.thread.finished.connect(self.on_finished)
        self.thread.start()

    def on_progress(self, cur, total):
        self.progress_label.setText(f"{cur}/{total}")

    def color_for_volume(self, vol: float) -> QtGui.QColor:
        if vol >= VOL_STRONG:
            return QtGui.QColor(28, 120, 28, 200)  # green
        if vol >= VOL_MODERATE:
            return QtGui.QColor(200, 170, 30, 200)  # yellow
        return QtGui.QColor(160, 30, 30, 200)  # red

    def color_for_volatility(self, volat: float) -> QtGui.QColor:
        if np.isnan(volat):
            return QtGui.QColor(80,80,80,60)
        if volat <= VOLAT_LOW:
            return QtGui.QColor(28, 120, 28, 200)
        if volat <= VOLAT_MOD:
            return QtGui.QColor(200, 170, 30, 200)
        return QtGui.QColor(160, 30, 30, 200)

    def color_for_reliability(self, score: int) -> QtGui.QColor:
        if score >= 8:
            return QtGui.QColor(28,120,28,220)
        if score >= 6:
            return QtGui.QColor(200,170,30,200)
        return QtGui.QColor(160,30,30,200)

    def on_finished(self, df_universe, df_rev1d, df_rev4h):
        self.refresh_btn.setEnabled(True)
        self.progress_label.setText("Done")
        try:
            if df_universe is None or df_universe.empty:
                self.status.showMessage("No liquid swing candidates found or error.")
                return
            # split bulls/bears
            self.df_bull = df_universe[df_universe['label'] == 'BULL'].sort_values(by='reliability', ascending=False)
            self.df_bear = df_universe[df_universe['label'] == 'BEAR'].sort_values(by='reliability', ascending=False)
            self.df_rev1d = df_rev1d if df_rev1d is not None else pd.DataFrame()
            self.df_rev4h = df_rev4h if df_rev4h is not None else pd.DataFrame()
            self.populate_main_table(self.bull_table, self.df_bull)
            self.populate_main_table(self.bear_table, self.df_bear)
            self.populate_reversal_table(self.rev4h_table, self.df_rev4h)
            self.populate_reversal_table(self.rev1d_table, self.df_rev1d)
            # save
            df_universe.to_csv(os.path.join(OUT_DIR, 'universe_full.csv'), index=False)
            self.df_rev1d.to_csv(os.path.join(OUT_DIR, 'reversals_1d.csv'), index=False)
            self.df_rev4h.to_csv(os.path.join(OUT_DIR, 'reversals_4h.csv'), index=False)
            write_html_report_split(df_universe, self.df_rev1d, self.df_rev4h, OUT_DIR, 'report.html') # type: ignore
            self.status.showMessage('Analysis complete. Files saved.')
        except Exception as e:
            self.status.showMessage(f'Error: {e}')

    def populate_main_table(self, table: QtWidgets.QTableWidget, df: pd.DataFrame):
        table.setRowCount(0)
        if df is None or df.empty:
            return
        table.setRowCount(len(df))
        for r, (_, row) in enumerate(df.iterrows()):
            table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(r+1)))
            table.setItem(r, 1, QtWidgets.QTableWidgetItem(str(row.get('symbol', ''))))
            vol = safe_float(row.get('vol', 0))
            vol_item = QtWidgets.QTableWidgetItem(f"{vol/1_000_000:.2f}M")
            vol_item.setBackground(QtGui.QBrush(self.color_for_volume(vol)))
            vol_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 2, vol_item)
            atr = safe_float(row.get('atr_pct', np.nan))
            volat_item = QtWidgets.QTableWidgetItem(f"{atr:.2f}%" if not np.isnan(atr) else '-')
            volat_item.setBackground(QtGui.QBrush(self.color_for_volatility(atr)))
            volat_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 3, volat_item)
            rel = int(row.get('reliability', 0))
            rel_item = QtWidgets.QTableWidgetItem(str(rel))
            rel_item.setBackground(QtGui.QBrush(self.color_for_reliability(rel)))
            rel_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 4, rel_item)
            m = QtWidgets.QTableWidgetItem('Open')
            m.setForeground(QtGui.QBrush(QtGui.QColor('#0b74de')))
            table.setItem(r, 5, m)

    def populate_reversal_table(self, table: QtWidgets.QTableWidget, df: pd.DataFrame):
        table.setRowCount(0)
        if df is None or df.empty:
            return
        table.setRowCount(len(df))
        for r, (_, row) in enumerate(df.iterrows()):
            table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(r+1)))
            table.setItem(r, 1, QtWidgets.QTableWidgetItem(str(row.get('symbol', ''))))
            table.setItem(r, 2, QtWidgets.QTableWidgetItem(str(row.get('timeframe', ''))))
            typ = str(row.get('type', ''))
            titem = QtWidgets.QTableWidgetItem(typ)
            if typ.upper() == 'BULL':
                titem.setForeground(QtGui.QBrush(QtGui.QColor('#7CFC00')))
            else:
                titem.setForeground(QtGui.QBrush(QtGui.QColor('#FF6B6B')))
            table.setItem(r, 3, titem)
            table.setItem(r, 4, QtWidgets.QTableWidgetItem(str(row.get('patterns', ''))))
            vol = safe_float(row.get('vol', 0))
            vol_item = QtWidgets.QTableWidgetItem(f"{vol/1_000_000:.2f}M")
            vol_item.setBackground(QtGui.QBrush(self.color_for_volume(vol)))
            vol_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 5, vol_item)
            volat = safe_float(row.get('volat', np.nan))
            volat_item = QtWidgets.QTableWidgetItem(f"{volat:.2f}%" if not np.isnan(volat) else '-')
            volat_item.setBackground(QtGui.QBrush(self.color_for_volatility(volat)))
            volat_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 6, volat_item)
            # compute reliability for reversal row
            rel = compute_reliability({'pa_trend': row.get('daily_trend','CHOPPY'), 'ind_trend': row.get('daily_ind','CHOPPY'), 'vol': vol, 'atr_pct': volat, 'weekly_trend': row.get('weekly_trend','CHOPPY'), 'pattern_confirmed': row.get('pattern_confirmed', True)})
            rel_item = QtWidgets.QTableWidgetItem(str(rel))
            rel_item.setBackground(QtGui.QBrush(self.color_for_reliability(rel)))
            rel_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 7, rel_item)
            m = QtWidgets.QTableWidgetItem('Open')
            m.setForeground(QtGui.QBrush(QtGui.QColor('#0b74de')))
            table.setItem(r, 8, m)

    def on_cell_clicked(self, row, col):
        try:
            table = self.sender()
            sym_item = table.item(row, 1)
            if sym_item is None:
                return
            sym = sym_item.text()
            if col == table.columnCount()-1:
                webbrowser.open(binance_market_link(sym))
        except Exception:
            pass

    def on_reversal_cell_clicked(self, row, col):
        try:
            table = self.sender()
            sym_item = table.item(row, 1)
            if sym_item is None:
                return
            sym = sym_item.text()
            if col == table.columnCount()-1:
                webbrowser.open(binance_market_link(sym))
                return
            typ_item = table.item(row, 3)
            typ = typ_item.text() if typ_item is not None else ''
            if typ.upper() == 'BULL':
                color = QtGui.QColor(28, 120, 28, 120)
            else:
                color = QtGui.QColor(160, 30, 30, 120)
            cur = table.item(row,1)
            if cur.background().color().alpha() == color.alpha() and cur.background().color().name() == color.name():
                for c in range(table.columnCount()):
                    table.item(row,c).setBackground(QtGui.QBrush())
            else:
                for c in range(table.columnCount()):
                    table.item(row,c).setBackground(QtGui.QBrush(color))
        except Exception:
            pass

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        else:
            super().keyPressEvent(event)

# ---------- Launch ----------
def main():
    app = QtWidgets.QApplication(sys.argv)
    if os.path.exists(ICON_PATH):
        app.setWindowIcon(QtGui.QIcon(ICON_PATH))
    
    # Show login dialog first
    login = LoginDialog()
    if login.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        sys.exit()  # Exit if login cancelled or failed
    
    # Only show main window if login successful
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
