#!/usr/bin/env bash
set -euo pipefail

# Настройки — можно изменить
ORIGINAL_REPO="teslamihail842-netizen/grafik"
NEW_BRANCH="ci/add-ci-and-refactor-triangle-detector"
PR_TITLE="Add CI, Docker, Redis caching and refactor triangle detector"
PR_BODY="Добавлены: улучшенный app.py (фикс matplotlib, кэширование через Redis/SimpleCache), тесты pytest, Dockerfile, docker-compose и workflow GitHub Actions (black/flake8/pytest)."

# Проверки
command -v git >/dev/null 2>&1 || { echo "git не найден. Установите git и повторите."; exit 1; }
command -v gh >/dev/null 2>&1 || { echo "GitHub CLI (gh) не найден. Установите gh и выполните gh auth login."; exit 1; }

echo "Проверка авторизации gh..."
if ! gh auth status >/dev/null 2>&1; then
  echo "Вы не авторизованы в gh. Выполните: gh auth login"
  exit 1
fi

# Получаем ваш github-логин
GH_USER=$(gh api user --jq .login)
echo "Ваш GitHub логин: ${GH_USER}"

# Получаем дефолтную ветку исходного репозитория
echo "Получаем дефолтную ветку репозитория ${ORIGINAL_REPO}..."
DEFAULT_BRANCH=$(gh api repos/${ORIGINAL_REPO} --jq .default_branch)
echo "Default branch: ${DEFAULT_BRANCH}"

# Форк и клонирование (если форк уже есть, gh fork --clone=true попытается клонировать ваш форк)
echo "Форк/клонирование репозитория..."
gh repo fork ${ORIGINAL_REPO} --clone=true --remote=true --org='' || true
REPO_DIR=$(basename "${ORIGINAL_REPO}")

cd "${REPO_DIR}"

# Создаём новую ветку
git checkout -b "${NEW_BRANCH}"

# --- Запись файлов ---
echo "Запись файлов..."

cat > app.py <<'PY_APP'
#!/usr/bin/env python3
"""
Flask app for triangle pattern detection with caching, robust plotting and safer defaults.

Endpoints:
 - /analyze  -> JSON with detected patterns
 - /plot     -> PNG image with price and detected triangle lines/pivots
"""
import os
from io import BytesIO
from datetime import timedelta

from flask import Flask, request, jsonify, send_file, Response
from flask_caching import Cache
import yfinance as yf
import pandas as pd
import numpy as np

# Set non-interactive backend BEFORE importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

# App setup
app = Flask(__name__)
app.config.setdefault('JSONIFY_PRETTYPRINT_REGULAR', False)

# Caching config: prefer Redis if REDIS_URL env var present, else SimpleCache
REDIS_URL = os.environ.get('REDIS_URL', None)
if REDIS_URL:
    app.config.update({
        'CACHE_TYPE': 'RedisCache',
        'CACHE_REDIS_URL': REDIS_URL,
        'CACHE_DEFAULT_TIMEOUT': int(os.environ.get('CACHE_DEFAULT_TIMEOUT', 600))
    })
else:
    app.config.update({
        'CACHE_TYPE': 'SimpleCache',
        'CACHE_DEFAULT_TIMEOUT': int(os.environ.get('CACHE_DEFAULT_TIMEOUT', 300))
    })
cache = Cache(app)


def _time_as_days(df):
    """
    Convert index to float days since start for regression x-axis.
    Works when df.index is DatetimeIndex. If not, fallback to integer indices.
    """
    if isinstance(df.index, pd.DatetimeIndex):
        try:
            ts_ns = df.index.view(np.int64)
        except Exception:
            ts_ns = df.index.astype('int64')
        days = ts_ns / 1e9 / 86400.0
        return days - days[0]
    else:
        return np.arange(len(df), dtype=float)


def detect_triangle_patterns(df,
                             prominence=None,
                             distance=None,
                             min_pivots=3,
                             flat_thresh=1e-3,
                             slope_thresh=1e-5):
    """
    Detect triangle patterns using scipy.signal.find_peaks for pivot detection.
    Returns DataFrame with found formations (may be empty).
    """
    if not isinstance(df, (pd.DataFrame,)) or 'Close' not in df.columns or len(df) < 20:
        return pd.DataFrame([])

    close = df['Close'].values.astype(float)
    n = len(close)

    highs_arr = df['High'].values.astype(float) if 'High' in df.columns else close
    lows_arr = df['Low'].values.astype(float) if 'Low' in df.columns else close

    price_std = float(np.std(close)) if n > 0 else 0.0
    if prominence is None:
        prom = max(price_std * 0.15, max(price_std * 0.05, 1e-6))
    else:
        try:
            prom = float(prominence)
        except Exception:
            prom = max(price_std * 0.15, 1e-6)

    if distance is None:
        dist = max(3, int(max(3, n * 0.03)))
    else:
        try:
            dist = max(1, int(distance))
        except Exception:
            dist = max(3, int(n * 0.03))

    try:
        peaks_high, _ = find_peaks(highs_arr, prominence=prom, distance=dist)
        peaks_low, _ = find_peaks(-lows_arr, prominence=prom, distance=dist)
    except Exception:
        app.logger.exception("find_peaks failed")
        return pd.DataFrame([])

    if len(peaks_high) < min_pivots or len(peaks_low) < min_pivots:
        return pd.DataFrame([])

    x_all = _time_as_days(df)
    x_high = x_all[peaks_high]
    y_high = highs_arr[peaks_high]
    x_low = x_all[peaks_low]
    y_low = lows_arr[peaks_low]

    try:
        slope_high, intercept_high = np.polyfit(x_high, y_high, 1)
        slope_low, intercept_low = np.polyfit(x_low, y_low, 1)
    except Exception:
        app.logger.exception("polyfit failed")
        return pd.DataFrame([])

    mean_price = np.mean(close) if n > 0 else 0.0
    slope_high_rel = slope_high / mean_price if mean_price != 0 else 0.0
    slope_low_rel = slope_low / mean_price if mean_price != 0 else 0.0

    triangle_type = None
    if abs(slope_high_rel) < flat_thresh and slope_low_rel > slope_thresh:
        triangle_type = 'ascending'
    elif abs(slope_low_rel) < flat_thresh and slope_high_rel < -slope_thresh:
        triangle_type = 'descending'
    elif (slope_high_rel < -slope_thresh) and (slope_low_rel > slope_thresh):
        triangle_type = 'symmetrical'
    else:
        return pd.DataFrame([])

    denom = (slope_high - slope_low)
    intersect_x = None
    intersect_date = None
    if abs(denom) > 1e-12:
        intersect_x = (intercept_low - intercept_high) / denom
        if isinstance(df.index, pd.DatetimeIndex):
            days = _time_as_days(df)
            ix = int(np.argmin(np.abs(days - intersect_x)))
            ix = max(0, min(ix, n - 1))
            intersect_date = str(df.index[ix])
        else:
            ix = int(round(intersect_x))
            if 0 <= ix < n:
                intersect_date = str(df.index[ix])
            else:
                intersect_date = None

    last_x = _time_as_days(df)[-1]
    high_at_last = slope_high * last_x + intercept_high
    low_at_last = slope_low * last_x + intercept_low
    gap = high_at_last - low_at_last
    gap_rel = gap / mean_price if mean_price != 0 else np.inf
    confidence = max(0.0, 1.0 - min(1.0, abs(gap_rel) * 10))

    start_idx = int(min(peaks_high.min(), peaks_low.min()))
    end_idx = int(max(peaks_high.max(), peaks_low.max()))
    start_date = str(df.index[max(0, min(start_idx, n - 1))])
    end_date = str(df.index[max(0, min(end_idx, n - 1))])

    y_high_line = (slope_high * _time_as_days(df) + intercept_high).tolist()
    y_low_line = (slope_low * _time_as_days(df) + intercept_low).tolist()

    result = {
        'type': triangle_type,
        'start_index': start_idx,
        'end_index': end_idx,
        'start_date': start_date,
        'end_date': end_date,
        'slope_high': float(slope_high),
        'slope_low': float(slope_low),
        'slope_high_rel': float(slope_high_rel),
        'slope_low_rel': float(slope_low_rel),
        'intersect_x_days': float(intersect_x) if intersect_x is not None else None,
        'intersect_date': intersect_date,
        'gap_last': float(gap),
        'gap_last_rel': float(gap_rel),
        'confidence': float(confidence),
        'num_high_pivots': int(len(peaks_high)),
        'num_low_pivots': int(len(peaks_low)),
        'highs_indices': [int(i) for i in peaks_high],
        'lows_indices': [int(i) for i in peaks_low],
        'line_high': y_high_line,
        'line_low': y_low_line,
    }

    return pd.DataFrame([result])


def find_triangles_in_series(df, window_size=60, step=10, **detect_kwargs):
    """
    Scan the series with a sliding window and collect all triangle detections.
    """
    n = len(df)
    try:
        window_size = max(5, int(window_size))
    except Exception:
        window_size = 60
    try:
        step = max(1, int(step))
    except Exception:
        step = 10

    if n < window_size:
        patterns = detect_triangle_patterns(df, **detect_kwargs)
        if patterns.empty:
            return pd.DataFrame([])
        rec = patterns.to_dict('records')[0]
        rec['start_index_global'] = rec['start_index']
        rec['end_index_global'] = rec['end_index']
        rec['start_date_global'] = rec['start_date']
        rec['end_date_global'] = rec['end_date']
        rec['highs_indices_global'] = rec.get('highs_indices', [])
        rec['lows_indices_global'] = rec.get('lows_indices', [])
        return pd.DataFrame([rec])

    results = []
    for start in range(0, n - window_size + 1, step):
        end = start + window_size
        sub = df.iloc[start:end].copy()
        pat = detect_triangle_patterns(sub, **detect_kwargs)
        if not pat.empty:
            rec = pat.to_dict('records')[0]
            rec['start_index_global'] = start + rec['start_index']
            rec['end_index_global'] = start + rec['end_index']
            rec['start_date_global'] = str(df.index[max(0, min(rec['start_index_global'], n - 1))])
            rec['end_date_global'] = str(df.index[max(0, min(rec['end_index_global'], n - 1))])
            rec['highs_indices_global'] = [start + i for i in rec.get('highs_indices', [])]
            rec['lows_indices_global'] = [start + i for i in rec.get('lows_indices', [])]

            try:
                x_all_global = _time_as_days(df)
                slope_high = rec['slope_high']
                slope_low = rec['slope_low']

                if rec.get('highs_indices'):
                    idx0 = rec['highs_indices'][0]
                    x0_local = _time_as_days(sub)[idx0]
                    y0 = sub['High'].values[idx0] if 'High' in sub.columns else sub['Close'].values[idx0]
                    intercept_high = float(y0) - float(slope_high) * float(x0_local)
                else:
                    if rec.get('line_high'):
                        x0_local = _time_as_days(sub)[0]
                        intercept_high = float(rec['line_high'][0]) - float(slope_high) * float(x0_local)
                    else:
                        intercept_high = 0.0

                if rec.get('lows_indices'):
                    idx1 = rec['lows_indices'][0]
                    x1_local = _time_as_days(sub)[idx1]
                    y1 = sub['Low'].values[idx1] if 'Low' in sub.columns else sub['Close'].values[idx1]
                    intercept_low = float(y1) - float(slope_low) * float(x1_local)
                else:
                    if rec.get('line_low'):
                        x1_local = _time_as_days(sub)[0]
                        intercept_low = float(rec['line_low'][0]) - float(slope_low) * float(x1_local)
                    else:
                        intercept_low = 0.0

                rec['line_high'] = (slope_high * x_all_global + intercept_high).tolist()
                rec['line_low'] = (slope_low * x_all_global + intercept_low).tolist()
            except Exception:
                app.logger.exception("Failed to recompute global lines for pattern")
            results.append(rec)

    if not results:
        return pd.DataFrame([])

    return pd.DataFrame(results)


@cache.memoize(timeout=600)
def _download_cached(ticker: str, period: str):
    """Download via yfinance and cache DataFrame (picklable)."""
    try:
        df = yf.download(ticker, period=period, progress=False)
        if isinstance(df, pd.DataFrame):
            # ensure DateTimeIndex if possible
            if not isinstance(df.index, pd.DatetimeIndex):
                try:
                    df.index = pd.to_datetime(df.index)
                except Exception:
                    pass
        return df
    except Exception:
        app.logger.exception("yfinance download failed")
        return pd.DataFrame([])


def _get_stock(ticker: str, period: str):
    key = f"stock:{ticker}:{period}"
    # Using cache memoization above ensures caching; here simply call it
    return _download_cached(ticker, period)


def _parse_common_args(req):
    ticker = req.args.get('ticker', 'AAPL')
    period = req.args.get('period', '3mo')

    try:
        min_pivots = int(req.args.get('min_pivots', 3))
    except Exception:
        min_pivots = 3

    prominence = req.args.get('prominence', None)
    distance = req.args.get('distance', None)
    try:
        flat_thresh = float(req.args.get('flat_thresh', 1e-3))
    except Exception:
        flat_thresh = 1e-3
    try:
        slope_thresh = float(req.args.get('slope_thresh', 1e-5))
    except Exception:
        slope_thresh = 1e-5

    scan = req.args.get('scan', 'false').lower() in ('1', 'true', 'yes')
    try:
        window_size = int(req.args.get('window_size', 60))
    except Exception:
        window_size = 60
    try:
        step = int(req.args.get('step', 10))
    except Exception:
        step = 10

    try:
        prominence_val = float(prominence) if (prominence is not None and prominence != '') else None
    except Exception:
        prominence_val = None
    try:
        distance_val = int(distance) if (distance is not None and distance != '') else None
    except Exception:
        distance_val = None

    detect_kwargs = {
        'prominence': prominence_val,
        'distance': distance_val,
        'min_pivots': min_pivots,
        'flat_thresh': flat_thresh,
        'slope_thresh': slope_thresh
    }

    return ticker, period, scan, window_size, step, detect_kwargs


@app.route('/analyze', methods=['GET'])
def analyze():
    """
    /analyze endpoint - returns JSON
    """
    ticker, period, scan, window_size, step, detect_kwargs = _parse_common_args(request)

    stock = _get_stock(ticker, period)
    if stock is None or (isinstance(stock, pd.DataFrame) and stock.empty):
        return jsonify({'ticker': ticker, 'patterns_found': 0, 'patterns': []}), 200

    if scan:
        patterns = find_triangles_in_series(stock, window_size=window_size, step=step, **detect_kwargs)
    else:
        patterns = detect_triangle_patterns(stock, **detect_kwargs)

    patterns_list = []
    if isinstance(patterns, pd.DataFrame) and not patterns.empty:
        patterns_list = patterns.to_dict('records')

    return jsonify({
        'ticker': ticker,
        'rows': len(stock),
        'patterns_found': len(patterns_list),
        'patterns': patterns_list
    }), 200


@app.route('/plot', methods=['GET'])
def plot_patterns():
    """
    /plot endpoint - returns PNG
    """
    ticker, period, scan, window_size, step, detect_kwargs = _parse_common_args(request)

    stock = _get_stock(ticker, period)
    if stock is None or (isinstance(stock, pd.DataFrame) and stock.empty):
        return Response("No data for ticker", status=404)

    if scan:
        patterns = find_triangles_in_series(stock, window_size=window_size, step=step, **detect_kwargs)
    else:
        patterns = detect_triangle_patterns(stock, **detect_kwargs)

    plt.style.use('seaborn-darkgrid')
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(stock.index, stock['Close'], label=f'{ticker} Close', color='black', lw=1.2)

    if isinstance(patterns, pd.DataFrame) and patterns.empty:
        ax.set_title(f'{ticker} — no triangle patterns detected')
    else:
        count = len(patterns) if isinstance(patterns, pd.DataFrame) else (len(patterns) if isinstance(patterns, list) else 1)
        ax.set_title(f'{ticker} — {count} triangle(s) detected')
        colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
        recs = patterns.to_dict('records') if isinstance(patterns, pd.DataFrame) else (patterns if isinstance(patterns, list) else [patterns])
        for i, rec in enumerate(recs):
            color = colors[i % len(colors)]
            try:
                line_high = rec.get('line_high', None)
                line_low = rec.get('line_low', None)
                if line_high and len(line_high) == len(stock):
                    ax.plot(stock.index, line_high, color=color, linestyle='--', label=f'High line {i+1}')
                if line_low and len(line_low) == len(stock):
                    ax.plot(stock.index, line_low, color=color, linestyle='-', label=f'Low line {i+1}')
            except Exception:
                app.logger.exception("Plotting lines failed for pattern")

            highs_idx = rec.get('highs_indices_global') or rec.get('highs_indices') or []
            lows_idx = rec.get('lows_indices_global') or rec.get('lows_indices') or []
            try:
                if len(highs_idx) > 0:
                    hi_idx = [int(max(0, min(int(j), len(stock) - 1))) for j in highs_idx]
                    ax.scatter(stock.index[hi_idx],
                               stock['High'].values[hi_idx] if 'High' in stock.columns else stock['Close'].values[hi_idx],
                               marker='^', color=color, s=60, edgecolors='k', zorder=5)
                if len(lows_idx) > 0:
                    lo_idx = [int(max(0, min(int(j), len(stock) - 1))) for j in lows_idx]
                    ax.scatter(stock.index[lo_idx],
                               stock['Low'].values[lo_idx] if 'Low' in stock.columns else stock['Close'].values[lo_idx],
                               marker='v', color=color, s=60, edgecolors='k', zorder=5)
            except Exception:
                app.logger.exception("Plotting pivots failed for pattern")

            try:
                end_date_idx = int(rec.get('end_index_global', rec.get('end_index', len(stock) - 1)))
                end_date_idx = max(0, min(end_date_idx, len(stock) - 1))
                end_date = stock.index[end_date_idx]
                txt = f"{rec.get('type')} (conf {rec.get('confidence', 0):.2f})"
                ax.annotate(txt, xy=(end_date, float(stock['Close'].values[end_date_idx])),
                            xytext=(10, 10), textcoords='offset points', color=color, fontsize=9,
                            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
            except Exception:
                app.logger.exception("Annotating failed for pattern")

    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.legend(loc='best', fontsize='small')

    buf = BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format='png', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype='image/png', as_attachment=False, download_name=f'{ticker}_triangles.png')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=os.environ.get('FLASK_DEBUG', 'False').lower() in ('1', 'true'))
PY_APP

cat > requirements.txt <<'REQ'
flask>=2.0
flask-caching>=1.10
yfinance>=0.2
pandas>=1.3
numpy>=1.21
scipy>=1.7
matplotlib>=3.4
redis>=4.0
gunicorn>=20.0
pytest>=7.0
REQ

mkdir -p tests
cat > tests/test_detection.py <<'PY_TEST'
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from app import detect_triangle_patterns, find_triangles_in_series

def make_timeseries(n=200, start=None):
    if start is None:
        start = datetime(2020, 1, 1)
    idx = pd.date_range(start=start, periods=n, freq='D')
    return idx

def test_ascending_triangle_detected():
    n = 200
    idx = make_timeseries(n)
    # Construct ascending triangle:
    highs = 100 + np.random.normal(scale=0.5, size=n)
    lows = np.linspace(80, 95, n) + np.random.normal(scale=0.5, size=n)
    close = (highs + lows) / 2 + np.random.normal(scale=0.5, size=n)
    df = pd.DataFrame({'High': highs, 'Low': lows, 'Close': close}, index=idx)
    pat = detect_triangle_patterns(df, min_pivots=3)
    assert not pat.empty
    assert pat.iloc[0]['type'] == 'ascending'

def test_descending_triangle_detected():
    n = 200
    idx = make_timeseries(n)
    highs = np.linspace(120, 105, n) + np.random.normal(scale=0.5, size=n)
    lows = 90 + np.random.normal(scale=0.5, size=n)
    close = (highs + lows) / 2 + np.random.normal(scale=0.5, size=n)
    df = pd.DataFrame({'High': highs, 'Low': lows, 'Close': close}, index=idx)
    pat = detect_triangle_patterns(df, min_pivots=3)
    assert not pat.empty
    assert pat.iloc[0]['type'] == 'descending'

def test_symmetrical_triangle_detected():
    n = 240
    idx = make_timeseries(n)
    highs = np.linspace(130, 100, n) + np.random.normal(scale=0.5, size=n)
    lows = np.linspace(80, 110, n) + np.random.normal(scale=0.5, size=n)
    close = (highs + lows) / 2 + np.random.normal(scale=0.5, size=n)
    df = pd.DataFrame({'High': highs, 'Low': lows, 'Close': close}, index=idx)
    pat = detect_triangle_patterns(df, min_pivots=3)
    assert not pat.empty
    assert pat.iloc[0]['type'] == 'symmetrical'

def test_scan_finds_patterns():
    n = 400
    idx = make_timeseries(n)
    highs = 120 + np.random.normal(scale=0.5, size=n)
    lows = 80 + np.random.normal(scale=0.5, size=n)
    start, length = 150, 60
    highs[start:start+length] = np.linspace(130, 100, length) + np.random.normal(scale=0.5, size=length)
    lows[start:start+length] = np.linspace(80, 110, length) + np.random.normal(scale=0.5, size=length)
    close = (highs + lows) / 2 + np.random.normal(scale=0.5, size=n)
    df = pd.DataFrame({'High': highs, 'Low': lows, 'Close': close}, index=idx)
    pats = find_triangles_in_series(df, window_size=80, step=10, min_pivots=3)
    assert not pats.empty
    types = [r['type'] for r in pats.to_dict('records')]
    assert 'symmetrical' in types or 'ascending' in types or 'descending' in types
PY_TEST

cat > README.md <<'RD'
# Triangle Detector Flask App

Этот репозиторий содержит Flask-приложение для обнаружения ценовых "треугольников" (ascending / descending / symmetrical) в исторических данных акций.

Основные возможности
- /analyze — JSON с найденными паттернами
- /plot — PNG-изображение графика с отмеченными линиями и опорными точками
- кэширование скачанных данных (Redis при наличии REDIS_URL, иначе SimpleCache)
- безопасная обработка параметров и устойчивые настройки по умолчанию
- unit-тесты (pytest)
- Docker + docker-compose (включая Redis) для локального развёртывания

Запуск локально (без Docker)
1. Установите зависимости:
   python -m pip install -r requirements.txt
2. Запустите:
   FLASK_DEBUG=1 python app.py
3. Примеры:
   - http://localhost:5000/analyze?ticker=AAPL&period=3mo
   - http://localhost:5000/plot?ticker=MSFT&period=6mo&scan=true

Запуск с Redis (локально, docker-compose)
1. Установите Docker и docker-compose
2. Запустите:
   docker-compose up --build
3. Приложение будет доступно на http://localhost:5000

Тесты
- Запуск:
  pytest -q

Замечания
- Для production используйте gunicorn (в Dockerfile уже используется gunicorn).
- По умолчанию кэш живёт 600 секунд (можно настроить через переменную окружения CACHE_DEFAULT_TIMEOUT).
- Параметры endpoint'ов: `ticker`, `period`, `min_pivots`, `prominence`, `distance`, `flat_thresh`, `slope_thresh`, `scan`, `window_size`, `step`.
RD

cat > Dockerfile <<'DOCKER'
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    gfortran \
    libatlas-base-dev \
    liblapack-dev \
    libpng-dev \
    libfreetype6-dev \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 5000

CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app", "--log-level", "info"]
DOCKER

cat > docker-compose.yml <<'DC'
version: '3.8'
services:
  redis:
    image: redis:7-alpine
    container_name: triangle_redis
    restart: unless-stopped
    ports:
      - "6379:6379"

  web:
    build: .
    container_name: triangle_web
    restart: unless-stopped
    depends_on:
      - redis
    environment:
      - REDIS_URL=redis://redis:6379/0
      - CACHE_DEFAULT_TIMEOUT=600
    ports:
      - "5000:5000"
    volumes:
      - .:/app
DC

mkdir -p .github/workflows
cat > .github/workflows/ci.yml <<'CI'
name: CI — tests & lint

on:
  push:
    branches: [ "**" ]
  pull_request:
    branches: [ "**" ]

jobs:
  test-and-lint:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.11]
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}

      - name: Cache pip
        uses: actions/cache@v4
        with:
          path: ~/.cache/pip
          key: ${{ runner.os }}-pip-${{ hashFiles('**/requirements.txt') }}
          restore-keys: |
            ${{ runner.os }}-pip-

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install black flake8

      - name: Run tests (pytest)
        run: |
          pytest -q --junitxml=test-results.xml

      - name: Upload test results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: test-results
          path: test-results.xml

      - name: Run black (format check)
        run: |
          black --check .

      - name: Run flake8 (lint)
        run: |
          flake8 .
CI

# --- git add / commit / push ---
git add app.py requirements.txt tests test_detection.py README.md Dockerfile docker-compose.yml .github || true
# Ensure we add all new files; some shells / git may complain if path missing => add everything
git add -A

git commit -m "${PR_TITLE}" || echo "Нет изменений для коммита (возможно файлы уже актуальны)."

# Push to your fork (origin should point to your fork thanks to gh fork --clone=true)
echo "Пушим ветку в ваш форк..."
git push -u origin "${NEW_BRANCH}"

# Создаём PR: base = ORIGINAL_REPO default branch
echo "Создаём PR..."
gh pr create --base "${ORIGINAL_REPO%/*}:${DEFAULT_BRANCH}" --head "${GH_USER}:${NEW_BRANCH}" --title "${PR_TITLE}" --body "${PR_BODY}"

echo "Готово. PR создан (если всё прошло успешно)."
