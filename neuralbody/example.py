"""Finds the example characters of the series: they come with the engine. An older engine without them: fetched once from its repo.

alex()   Alex, by DragonLord1998 (CC BY 4.0); the head is based on GNM by Google (Apache 2.0)
sam()    Sam, made from the body data of MakeHuman (CC0)

The variable NEURAL_EXAMPLES can name a folder with other files of these names."""

import os
import urllib.request
from pathlib import Path

import nce

WHERE = "https://raw.githubusercontent.com/DragonLord1998/NeuralCharacterEngine/main/examples/"


def find(name):
    own = os.environ.get("NEURAL_EXAMPLES")
    if own and (Path(own) / name).exists():
        return Path(own) / name
    if hasattr(nce, "example"):
        return Path(nce.example(name.removesuffix(".glb")))
    beside = Path(__file__).resolve().parents[2] / "NeuralCharacterEngine" / "examples" / name
    if beside.exists():
        return beside
    kept = Path.home() / ".cache" / "neuralbody" / name
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(".part")
        urllib.request.urlretrieve(WHERE + name, part)
        part.rename(kept)
    return kept


def alex():
    return find("alex.glb")


def sam():
    return find("sam.glb")
