from __future__ import annotations

from pathlib import Path

import requests


WARNINGS: list[str] = []


def warn(message: str) -> None:
    line = "=" * 60 + f"\nWARNING: {message}\n" + "=" * 60
    print(line)
    WARNINGS.append(message)


def save_warnings(path: Path) -> None:
    path.write_text("\n".join(WARNINGS), encoding="utf-8")


def make_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36",
            "Accept": "text/html,application/json,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )
    return session
