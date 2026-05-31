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
- `envelope_backtest*.py` 파일들은 전략 실험 버전별 백테스트 스크립트입니다.
