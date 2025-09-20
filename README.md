# Server (FastAPI)

## Environment Setup

Create a `.env` file in `server/` with keys you have:

```
GOOGLE_API_KEY=
GEMINI_API_KEY=
GEMINI_MODEL=gemini-1.5-flash
GOOGLE_CALENDAR_API_KEY=
WEATHER_API_KEY=
WEB_RESEARCH_AGENT_API_KEY=
```

Notes:
- `.env` is loaded by `config/settings.py` via `load_dotenv`.
- If both `GOOGLE_API_KEY` and `GEMINI_API_KEY` are set, `GOOGLE_API_KEY` is used.
- Calendar uses only `GOOGLE_CALENDAR_API_KEY`.

## Install & Run

```
cd server
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API: `http://localhost:8000`

## Folders
- datasets/uploaded_datasets: raw uploads
- datasets/processed_datasets: cleaned datasets

## Troubleshooting
- 403 Gemini blocked: enable Generative Language API and billing; try allowed model names.
- Dates: ensure a `date` column; service creates safe fallback if missing.
