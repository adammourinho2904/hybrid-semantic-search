import json,sqlite3,tempfile,unittest
from pathlib import Path
from evaluation.author_lookup import AuthorLookup,name_matches,parsed_names

class AuthorLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name)
        self.db=root/'papers.sqlite3';self.source=root/'source.jsonl';self.index=root/'authors.sqlite3'
        records=[
            {'id':'a','authors_parsed':[['Vaswani','Ashish',''],['Jones','Llion','']],'categories':'cs.CL','versions':[{'created':'Mon, 12 Jun 2017 00:00:00 GMT'}]},
            {'id':'b','authors_parsed':[['Vaswani','Other',''],['Smith','Ashish','']],'categories':'hep-ph','versions':[{'created':'Mon, 12 Jun 2020 00:00:00 GMT'}]},
            {'id':'c','authors_parsed':[['Balázs','C.','']],'categories':'cs.LG','versions':[{'created':'Mon, 1 Jan 2007 00:00:00 GMT'}]},
            {'id':'a','authors_parsed':[['Vaswani','Ashish',''],['Jones','Llion','']],'categories':'cs.CL','versions':[{'created':'Mon, 12 Jun 2017 00:00:00 GMT'}]},
        ]
        self.source.write_text(''.join(json.dumps(p)+'\n' for p in records))
        with sqlite3.connect(self.db) as con:
            con.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,source_position INTEGER)')
            con.executemany('INSERT INTO papers VALUES (?,?)',[('a',3),('b',1),('c',2)])
        self.lookup=AuthorLookup(self.db,self.source,self.index);self.lookup.build()
    def tearDown(self):self.tmp.cleanup()
    def test_full_name_not_cross_author_token_match(self):
        self.assertEqual([p['doc_id'] for p in self.lookup.lookup('Ashish Vaswani')],['a'])
        self.assertEqual(self.lookup.lookup('Llion Vaswani'),[])
        self.assertEqual(self.lookup.lookup('" OR 1=1 --'),[])
    def test_surname_initials_accents_and_order(self):
        self.assertEqual([p['doc_id'] for p in self.lookup.lookup('Vaswani')],['b','a'])
        self.assertEqual([p['doc_id'] for p in self.lookup.lookup('Vaswani A.')],['a'])
        self.assertEqual(self.lookup.lookup('C Balazs')[0]['matched_authors'],['C. Balázs'])
        self.assertEqual(self.lookup.lookup('Vas'),[])
    def test_filters_limits_and_snapshot_invalidation(self):
        self.assertEqual([p['doc_id'] for p in self.lookup.lookup('Vaswani','ml_2012_plus')],['a'])
        self.assertEqual(self.lookup.lookup('Balazs','ml_2012_plus'),[])
        self.assertEqual(len(self.lookup.lookup('Vaswani',limit=1)),1)
        self.source.write_text(self.source.read_text()+'\n')
        self.assertFalse(self.lookup.ready())
    def test_empty_and_no_initial_only_query(self):
        self.assertEqual(self.lookup.lookup(''),[])
        self.assertEqual(self.lookup.lookup('A'),[])
        self.assertTrue(name_matches('Vaswani Ashish','Ashish Vaswani'))
        self.assertEqual(parsed_names({'authors_parsed':[['Vaswani','Ashish','']]}),['Ashish Vaswani'])

if __name__=='__main__':unittest.main()
