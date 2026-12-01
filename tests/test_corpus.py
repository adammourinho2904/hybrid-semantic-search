import json
import sqlite3
import unittest
from evaluation.corpus import ML_CATEGORIES,ml_filter,ml_source_positions
from evaluation.backend import SearchInput

class CorpusTests(unittest.TestCase):
    def test_category_crosslisting_and_first_submission_boundary(self):
        con=sqlite3.connect(':memory:')
        con.execute('CREATE TABLE papers(source_position INTEGER,submitted_date TEXT,categories TEXT,update_date TEXT)')
        rows=[
            (0,'Sat, 31 Dec 2011 23:59:59 GMT',['cs.LG'],'2026-01-01'),
            (1,'Sun, 1 Jan 2012 00:00:00 GMT',['math.ST','cs.LG'],'2012-01-01'),
            (2,'Sun, 1 Jan 2012 00:00:00 GMT',['physics.optics'],'2026-01-01'),
            (3,'Mon, 2 Jan 2012 00:00:00 GMT',['cs.RO','cs.CV'],'2012-01-01'),
            (4,None,['cs.AI'],'2026-01-01'),
        ]
        con.executemany('INSERT INTO papers VALUES (?,?,?,?)',[(pos,date,json.dumps(cats),updated) for pos,date,cats,updated in rows])
        self.assertEqual(list(ml_source_positions(con)),[1,3])
        con.close()

    def test_vector_filter_uses_same_category_or_and_year_boundary(self):
        conditions=ml_filter().must
        self.assertEqual(conditions[0].key,'categories')
        self.assertEqual(conditions[0].match.any,list(ML_CATEGORIES))
        self.assertEqual(conditions[1].key,'submitted_year')
        self.assertEqual(conditions[1].range.gte,2012)

    def test_default_full_corpus_and_explicit_subset(self):
        self.assertEqual(SearchInput(query='test').corpus,'all')
        self.assertEqual(SearchInput(query='test',corpus='ml_2012_plus').corpus,'ml_2012_plus')
        with self.assertRaises(ValueError):SearchInput(query='test',corpus='unknown')
