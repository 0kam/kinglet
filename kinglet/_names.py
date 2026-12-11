"""Common-name lookup shared by Kinglet and the board's name table generator."""

import csv


def _read_names(lines, column: str) -> tuple[dict[int, str], dict[str, str]]:
    """({vocab index: name}, {Perch label: name}) from a names table; '#' lines are its notes."""
    rows = csv.reader(line for line in lines if not line.startswith("#"))
    head = next(rows)
    if column not in head:
        langs = ", ".join(h for h in head if h not in ("vocab_index", "label", "source"))
        raise ValueError(f"no names in {column!r}; the names file has: {langs}")
    k = head.index(column)
    idx = head.index("vocab_index")
    label = head.index("label") if "label" in head else None
    by_index, by_label = {}, {}
    for r in rows:
        if r[k]:
            by_index[int(r[idx])] = r[k]
            if label is not None:
                by_label[r[label]] = r[k]
    return by_index, by_label


def _row_common_name(own: str, sci: str, vocab_index: int, by_index: dict[int, str], by_label: dict[str, str]) -> str:
    return own or by_label.get(sci) or by_index.get(vocab_index, "")
