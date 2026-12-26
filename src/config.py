"""Typed config loader. Python 3.10 here, so tomli rather than tomllib."""
import os
from dataclasses import dataclass

import tomli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    paths: dict
    data: dict
    split: dict
    features: dict
    model: dict
    bootstrap: dict

    def path(self, key):
        return os.path.join(ROOT, self.paths[key])


def load_config(path=None):
    path = path or os.path.join(ROOT, "config.toml")
    with open(path, "rb") as fh:
        raw = tomli.load(fh)
    return Config(paths=raw["paths"], data=raw["data"], split=raw["split"],
                  features=raw["features"], model=raw["model"],
                  bootstrap=raw["bootstrap"])
