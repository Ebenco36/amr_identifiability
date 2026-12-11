"""Organism labels used for selecting episodes and rebuilding prior resistance."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Pathogen:
    name: str
    aliases: tuple[str, ...] = ()

    @classmethod
    def parse(cls, name, aliases=()):
        name = " ".join(name.split())
        if not name:
            raise ValueError("Specify a nonempty pathogen name")
        known = {
            "Escherichia coli": ("ecoli", "e. coli", "e.coli"),
            "Klebsiella pneumoniae": ("kp", "k. pneumoniae", "k.pneumoniae"),
        }
        for canonical, synonyms in known.items():
            if name.casefold() in (canonical.casefold(), *synonyms):
                return cls(canonical, tuple(dict.fromkeys((*synonyms, *aliases))))
        return cls(name, tuple(aliases))

    @property
    def pattern(self):
        labels = [re.escape(label.strip().lower()).replace(r"\ ", r"\s+")
                  for label in (self.name, *self.aliases) if label.strip()]
        # The legacy extracts include ESBL-prefixed labels. Other spelling
        # variants can be supplied explicitly without a species-wide prefix match.
        return r"^(esbl\s+)?(" + "|".join(labels) + ")$"
