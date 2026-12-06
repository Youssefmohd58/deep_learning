"""Reviewed corrections from the Milestone 1 training caption EDA."""
from __future__ import annotations

# Keep valid words and bird terms such as yellowy, coppery, and winglet.
# Omit ambiguous matches that would need contextual disambiguation.
TYPO_MAP: dict[str, str] = {
    'abdoment': 'abdomen',
    'absomen': 'abdomen',
    'bellyl': 'belly',
    'bellyt': 'belly',
    'bellyy': 'belly',
    'billl': 'bill',
    'birdh': 'bird',
    'birid': 'bird',
    'blaack': 'black',
    'blac': 'black',
    'blak': 'black',
    'bluie': 'blue',
    'breas': 'breast',
    'breatss': 'breasts',
    'brouwn': 'brown',
    'browish': 'brownish',
    'cown': 'crown',
    'ellow': 'yellow',
    'flatt': 'flat',
    'gren': 'green',
    'hite': 'white',
    'lardge': 'large',
    'lbird': 'bird',
    'metalic': 'metallic',
    'ourter': 'outer',
    'patterend': 'patterned',
    'samall': 'small',
    'secondarines': 'secondaries',
    'smalll': 'small',
    'smnall': 'small',
    'speckeled': 'speckled',
    'spoted': 'spotted',
    'supercillaries': 'superciliaries',
    'thhis': 'this',
    'whaite': 'white',
    'whiite': 'white',
    'wiith': 'with',
    'wiwth': 'with',
    'witrh': 'with',
}


def apply_typo_map(tokens: list[str], typo_map: dict[str, str] | None = None) -> list[str]:
    mapping = TYPO_MAP if typo_map is None else typo_map
    return [mapping.get(token, token) for token in tokens]
