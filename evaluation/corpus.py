"""Optional corpus restriction shared by sparse and dense retrieval."""
from email.utils import parsedate_to_datetime
from qdrant_client import models as qm

ML_CATEGORIES = ('cs.CV', 'cs.LG', 'cs.CL', 'cs.AI', 'cs.NE', 'cs.RO')
ML_START_YEAR = 2012

def ml_filter():
    # Qdrant matches an array payload when any category is in this list.
    return qm.Filter(must=[
        qm.FieldCondition(key='categories', match=qm.MatchAny(any=list(ML_CATEGORIES))),
        qm.FieldCondition(key='submitted_year', range=qm.Range(gte=ML_START_YEAR)),
    ])

def ml_source_positions(connection):
    """Canonical positions; use original submission, never last update year."""
    placeholders=','.join('?' for _ in ML_CATEGORIES)
    rows=connection.execute(
        'SELECT source_position,submitted_date FROM papers '
        'WHERE EXISTS (SELECT 1 FROM json_each(papers.categories) '
        f'WHERE value IN ({placeholders}))', ML_CATEGORIES)
    for position,date in rows:
        if date and parsedate_to_datetime(date).year >= ML_START_YEAR:
            yield position
