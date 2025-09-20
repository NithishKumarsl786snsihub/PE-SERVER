import os
from dotenv import load_dotenv

# Always load .env from the server project root (server/.env)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ENV_PATH = os.path.join(BASE_DIR, '.env')
load_dotenv(ENV_PATH)

class Settings:
    # Support multiple env var names for the Gemini/Google key
    # Prefer GOOGLE_API_KEY, then GEMINI_API_KEY, then GOOGLE_CALENDAR_API_KEY (user mistakenly set this sometimes)
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "") or os.getenv("GOOGLE_CALENDAR_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    WEATHER_API_KEY: str = os.getenv("WEATHER_API_KEY", "")
    WEB_RESEARCH_AGENT_API_KEY: str = os.getenv("WEB_RESEARCH_AGENT_API_KEY", "")

    # Optional unit cost for profit calculations
    # Accept multiple env names for convenience
    UNIT_COST: float = float(os.getenv("UNIT_COST", "") or os.getenv("DEFAULT_UNIT_COST", "0") or 0)



