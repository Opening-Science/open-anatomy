from __future__ import annotations

import re

from structures import (
    REFERENCE,
    node_name,
)


def test_node_name() -> None:
    assert node_name("UBERON:0002107") == "UBERON_0002107"
    assert node_name("FMA:12519") == "FMA_12519"


def test_unique_labels() -> None:
    labels = [structure.label for structure in REFERENCE]

    assert len(labels) == len(set(labels))


def test_unique_terms() -> None:
    terms = [structure.term for structure in REFERENCE]

    assert len(terms) == len(set(terms))


def test_valid_colours() -> None:
    for structure in REFERENCE:
        assert len(structure.colour) == 3, structure.label

        for component in structure.colour:
            assert 0 <= component <= 1, structure.label


def test_valid_term_formats() -> None:
    for structure in REFERENCE:
        assert re.fullmatch(
            r"(UBERON:\d{7}|FMA:\d+)",
            structure.term,
        ), structure.label
