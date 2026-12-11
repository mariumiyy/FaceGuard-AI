"""Main FastAPI + React web server entrypoint for FaceGuard AI.

Run with:
    python app.py
and open http://localhost:8000 in your browser.
"""

import uvicorn
from src.api.server import create_app

app = create_app()


def main() -> None:
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
