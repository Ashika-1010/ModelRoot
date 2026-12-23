"""Export deterministic OpenAPI JSON snapshot for the ModelRoot API (M28)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from app.main import create_app


def build_openapi_json() -> str:
    """Build deterministic formatted OpenAPI JSON without touching user databases."""
    with tempfile.TemporaryDirectory(prefix="modelroot_openapi_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        app = create_app(
            database_url=f"sqlite:///{(tmp_path / 'openapi.db').as_posix()}",
            storage_dir=tmp_path / "storage",
            run_db_migrations=False,
        )
        schema = app.openapi()
        app.state.modelroot.engine.dispose()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export_openapi",
        description="Write the deterministic ModelRoot FastAPI OpenAPI snapshot.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent.parent / "docs" / "openapi.json"),
        help="Destination path for OpenAPI JSON snapshot (default: docs/openapi.json).",
    )
    args = parser.parse_args(argv)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_openapi_json(), encoding="utf-8")
    print(f"OpenAPI snapshot written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
