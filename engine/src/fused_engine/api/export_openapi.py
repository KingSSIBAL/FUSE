"""Export OpenAPI 3.1 schema specification from FastAPI metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fused_engine.app import create_app


def export_openapi(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(create_app().openapi(), indent=2), encoding="utf-8")
    print(f"Exported OpenAPI schema to {output_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export FUSE Engine OpenAPI JSON")
    p.add_argument("--output", "-o", type=Path, default=Path(__file__).resolve().parents[4] / "openapi.json")
    export_openapi(p.parse_args().output)


if __name__ == "__main__":
    main()
