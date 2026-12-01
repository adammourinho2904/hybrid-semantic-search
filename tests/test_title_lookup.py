import json,sqlite3,tempfile,unittest
from pathlib import Path
from evaluation.title_lookup import TitleLookup,normalize_title

class TitleLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name)
        self.source=root/'papers.sqlite3';self.index=root/'titles.sqlite3'
        with sqlite3.connect(self.source) as con:
            con.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,title TEXT,categories TEXT,submitted_date TEXT)')
            con.executemany('INSERT INTO papers VALUES (?,?,?,?)',[
                ('new','Attention Is All You Need','["cs.CL"]','Mon, 12 Jun 2017 00:00:00 GMT'),
                ('old','Attention Is All You Need','["cs.CL"]','Mon, 1 Jan 2007 00:00:00 GMT'),
                ('other','Attention Is All You Need: A Survey','["cs.CL"]','Mon, 1 Jan 2018 00:00:00 GMT'),
                ('physics','An Exact Title','["hep-ph"]','Mon, 1 Jan 2018 00:00:00 GMT')])
        self.lookup=TitleLookup(self.source,self.index);self.lookup.build()
    def tearDown(self):self.tmp.cleanup()
    def test_normalized_equality_not_partial_match(self):
        self.assertEqual(self.lookup.lookup(' “ATTENTION  is all you need!” '),['new','old'])
        self.assertEqual(self.lookup.lookup('attention'),[])
        self.assertEqual(self.lookup.lookup('all attention you need is'),[])
        self.assertEqual(self.lookup.lookup('!!!'),[])
    def test_subset_filters_and_duplicate_titles(self):
        self.assertEqual(self.lookup.lookup('Attention Is All You Need','ml_2012_plus'),['new'])
        self.assertEqual(self.lookup.lookup('An Exact Title','ml_2012_plus'),[])
    def test_source_untouched_and_stale_index_rebuilt(self):
        import hashlib
        digest=hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.lookup.build();self.assertEqual(digest,hashlib.sha256(self.source.read_bytes()).hexdigest())
        with sqlite3.connect(self.source) as con:con.execute('UPDATE papers SET title=? WHERE doc_id=?',('Changed Title','new'))
        self.assertFalse(self.lookup.ready());self.assertEqual(self.lookup.lookup('Changed Title'),[])
        self.lookup.build();self.assertEqual(self.lookup.lookup('Changed Title'),['new'])
    def test_unicode_casefold_and_word_boundaries(self):
        self.assertEqual(normalize_title('Ｆｏｏ—Bar'),normalize_title('foo bar'))
        self.assertNotEqual(normalize_title('foobar'),normalize_title('foo bar'))

if __name__=='__main__':unittest.main()
