"""Native Windows 11 entry point for Book Me Up."""

from __future__ import annotations

import uvicorn

from app.config import load_settings


def main() -> None:
    cfg = load_settings()
    print(f"Book Me Up starting on http://{cfg.host}:{cfg.port}")
    print(f"Mode: {cfg.effective_mode} | Budget cap: ${cfg.max_book_cost_usd:.2f}")
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    main()
