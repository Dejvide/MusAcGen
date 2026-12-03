# setup file, so that pip can find the modules for midi2score transcription
from pathlib import Path
from setuptools import find_namespace_packages, setup

PKG_REL = "MIDI2ScoreTransformer-main/midi2scoretransformer"
abs_dir = Path(__file__).parent / PKG_REL
py_modules = [p.stem for p in abs_dir.glob("*.py") if p.stem != "__init__"]
subpackages = find_namespace_packages(where=PKG_REL)

setup(
    name="midi2scoretransformer",
    version="0.1.0",
    package_dir={
        "": PKG_REL,
        "midi2scoretransformer": PKG_REL,
    },
    packages=["midi2scoretransformer"]
    + [f"midi2scoretransformer.{p}" for p in subpackages]
    + subpackages,
    py_modules=py_modules,
)