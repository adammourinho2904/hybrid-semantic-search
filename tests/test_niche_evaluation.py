import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from scripts.evaluate_niche import read_judgments, score, paired_interval, write_json

class NicheJudgmentTests(unittest.TestCase):
    def write_rows(self, folder, rows):
        path=folder/'judgments.csv'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['topic_id','arxiv_id','grade','reason','assessor'])
            w.writeheader();w.writerows(rows)
        return path

    def test_blank_is_unjudged_and_zero_is_explicit_negative(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.write_rows(Path(d),[
                dict(topic_id='N01',arxiv_id='a',grade='',reason='',assessor=''),
                dict(topic_id='N01',arxiv_id='b',grade='0',reason='wrong problem',assessor='reviewer')])
            self.assertEqual(read_judgments(p,{'N01':['a','b']}),{'N01':{'b':0}})

    def test_duplicate_and_unexplained_labels_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            row=dict(topic_id='N01',arxiv_id='a',grade='3',reason='addresses need',assessor='reviewer')
            p=self.write_rows(Path(d),[row,row])
            with self.assertRaisesRegex(ValueError,'Duplicate'):read_judgments(p,{'N01':['a']})
            row['reason']='';p=self.write_rows(Path(d),[row])
            with self.assertRaisesRegex(ValueError,'reason and assessor'):read_judgments(p,{'N01':['a']})

    def test_scoring_incomplete_pool_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            write_json(folder/'topics.frozen.json',{'topics':[]})
            write_json(folder/'pool.json',{'N01':['a']})
            self.write_rows(folder,[dict(topic_id='N01',arxiv_id='a',grade='',reason='',assessor='')])
            with self.assertRaisesRegex(ValueError,'remain unjudged'):score(SimpleNamespace(output=folder))
            self.assertFalse((folder/'metrics.json').exists())

    def test_paired_uncertainty_uses_topic_differences(self):
        x=paired_interval([.1,-.1,0])
        self.assertEqual((x['wins'],x['ties'],x['losses'],x['topics']),(1,1,1,3))
        self.assertAlmostEqual(x['mean_delta'],0)
        self.assertLess(x['ci95_topic_bootstrap'][0],0)
        self.assertGreater(x['ci95_topic_bootstrap'][1],0)

if __name__=='__main__':unittest.main()
