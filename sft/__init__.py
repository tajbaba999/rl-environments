"""Expose the inner package when running python -m sft.* from the repo root."""

from pathlib import Path

__path__.insert(0, str(Path(__file__).parent / "sft"))
