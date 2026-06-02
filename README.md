# EnvelopeDownIndexProject

KOSPI/KRX 종목의 Envelope Down 전략을 실험하고 백테스트하는 Python 프로젝트입니다.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`.env`에는 키움 REST API 키를 넣어 사용합니다.

```dotenv
KIWOOM_APP_KEY=...
KIWOOM_SECRET_KEY=...
```

## Notes

- `.env`, 가상환경, IDE 설정, 로컬 캐시, parquet 시장 데이터, 백테스트 결과물은 Git에 올리지 않습니다.
- `market_data_store.py`는 키움 REST 데이터를 로컬 parquet 저장소에 수집/조회하는 CLI를 포함합니다.
- 현재 사용하는 백테스트 스크립트는 `envelope_backtest_v10.py`와 `envelope_backtest_5min.py`입니다.
- 오래된 백테스트 실험 코드는 `archive/backtests/`에 보관합니다.
- 백테스트 결과 CSV/TXT는 `results/backtests/`에 저장합니다.
- 5분봉 캐시는 `market_data/cache_5min/`에 저장합니다.
