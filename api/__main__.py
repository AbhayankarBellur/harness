"""CLI entrypoint to start the Harness Lab FastAPI server with Uvicorn."""

from __future__ import annotations

from pathlib import Path

import uvicorn

from .app import create_app
from .config import load_api_settings


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = load_api_settings(dotenv_path=repo_root / ".env")
    application = create_app(settings=settings)
    uvicorn.run(
        application,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
