"""Finds Alex, the free example character of the series (CC0): next to this repo, or fetched once from the engine's repo."""

import urllib.request
from pathlib import Path

WHERE = "https://raw.githubusercontent.com/DragonLord1998/NeuralCharacterEngine/main/examples/alex.glb"


def alex():
    beside = Path(__file__).resolve().parents[2] / "NeuralCharacterEngine" / "examples" / "alex.glb"
    if beside.exists():
        return beside
    kept = Path.home() / ".cache" / "neuralbody" / "alex.glb"
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(".part")
        urllib.request.urlretrieve(WHERE, part)
        part.rename(kept)
    return kept
