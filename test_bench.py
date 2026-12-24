import unittest
from bench import choose, workload, validate, MODELS, POLICIES


class Scheduler(unittest.TestCase):
    def setUp(self):
        self.jobs=workload('burst')[:2]
        self.load=dict.fromkeys(MODELS,70)
        self.cost=dict.fromkeys(MODELS,3)

    def pick(self,p,now=0):
        return choose(self.jobs,{'int8'},p,now,self.load,self.cost)['model']

    def test_order(self):
        self.assertEqual(self.pick('fifo'),'int8')
        self.assertEqual(self.pick('edf'),'intent')
        self.assertEqual(self.pick('sticky',99),'int8')

    def test_slack(self):
        self.assertEqual(self.pick('guard'),'int8')
        self.assertEqual(self.pick('guard',39),'intent')

    def test_age(self):
        self.jobs[1]['due']=500
        self.assertEqual(self.pick('guard',250),'intent')

    def test_dependencies(self):
        j=workload('chain')
        validate(j)
        with self.assertRaises(ValueError):
            validate(j[::-1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            validate(self.jobs*2)

    def test_all_results(self):
        import json
        from pathlib import Path
        report=json.loads(Path(__file__).with_name('runs.json').read_text())
        for s in report['scenarios'].values():
            jobs={j['id']:j for j in s['jobs']}
            self.assertEqual(set(r['policy'] for r in s['runs']),set(POLICIES))
            for r in s['runs']:
                end={}
                for e in r['events']:
                    j=jobs[e['id']]
                    self.assertNotIn(j['id'],end)
                    self.assertGreaterEqual(e['start']+.001,j['at'])
                    if 'parent' in j:
                        self.assertGreaterEqual(e['start'],end[j['parent']])
                    self.assertLessEqual(e['start'],e['loaded'])
                    self.assertLessEqual(e['loaded'],e['end'])
                    end[j['id']]=e['end']
                self.assertEqual(set(end),set(jobs))

    def test_drain_interruptible(self):
        self.jobs[0].update(fg=True,due=120)
        self.assertEqual(self.pick('drain',100),'int8')
        self.assertEqual(self.pick('drain',250),'intent')

    def test_no_peeking(self):
        for policy in POLICIES:
            self.assertEqual(choose(self.jobs[:1],set(),policy,0,self.load,self.cost)['id'],0)
