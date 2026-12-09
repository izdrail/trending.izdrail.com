"""Idempotent upsert on a model's natural unique key. The sync engine writes
through this so re-running a job replaces the same rows instead of duplicating
them (trafic's invariant: provider, website, date range / dimension values).

Sync is single-threaded, but an IntegrityError on the unique key is still
caught: the row loses the race, the session is rolled back and the row is
re-selected and updated, so a duplicate never aborts the run."""
from typing import Any, Dict

from sqlalchemy.exc import IntegrityError


def upsert_row(session, model, natural: Dict[str, Any], values: Dict[str, Any]):
    """Insert or update one row keyed by `natural` (columns of the unique key).

    `values` holds the remaining writable columns. Returns the row.
    """
    row = session.query(model).filter_by(**natural).first()
    if row is None:
        row = model(**natural, **values)
        session.add(row)
        try:
            session.flush()
        except IntegrityError:
            # Another writer inserted the same natural key first.
            session.rollback()
            row = session.query(model).filter_by(**natural).first()
            if row is None:
                raise
            for key, value in values.items():
                setattr(row, key, value)
    else:
        for key, value in values.items():
            setattr(row, key, value)
    return row
