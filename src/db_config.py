import os
from pathlib import Path

from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent

settings = dotenv_values(
    ROOT_DIR / ".env",
    interpolate=False
)


def get_setting(name, default=None):

    value = os.environ.get(
        name,
        settings.get(name, default)
    )

    if not value or not str(value).strip():
        raise RuntimeError(
            f"Missing environment variable: {name}"
        )

    return str(value)


DB_CONFIG = {
    "host": get_setting("POSTGRES_HOST", "localhost"),
    "port": int(get_setting("POSTGRES_PORT", "5432")),
    "dbname": get_setting("POSTGRES_DB", "ragbench"),
    "user": get_setting("POSTGRES_USER", "postgres"),
    "password": get_setting("POSTGRES_PASSWORD")
}

if DB_CONFIG["password"] == "CHANGE_ME":
    raise RuntimeError(
        "Configure POSTGRES_PASSWORD in .env"
    )
