"""Idempotent upsert on a model's natural unique key. The sync engine writes
through this so re-running a job replaces the same rows instead of duplicating
them (trafic's invariant: provider, website, date range / dimension values)."""
from typing import Any, Dict


def upsert_row(session, model, natural: Dict[str, Any], values: Dict[str, Any]):
    """Insert or update one row keyed by `natural` (columns of the unique key).

    `values` holds the remaining writable columns. Returns the row.
    """
    row = session.query(model).filter_by(**natural).first()
    if row is None:
        row = model(**natural, **values)
        session.add(row)
    else:
        for key, value in values.items():
            setattr(row, key, value)
    return row
