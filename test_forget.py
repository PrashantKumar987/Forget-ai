import unittest

from data import make_people, split
from pipeline import Pipeline


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.people = make_people(0)
        self.p = Pipeline(self.people)
        self.target = split(self.people)[0][0]

    def test_raw_delete_still_leaks(self):
        self.p.forget(self.target, "raw_only")
        self.assertEqual(self.p.ask(self.target, "city"), self.people[self.target]["city"])

    def test_traced_delete_removes_everything(self):
        self.p.ask(self.target, "city")
        self.p.forget(self.target, "traced")
        self.assertEqual(self.p.trace(self.target), [])
        self.assertEqual(self.p.ask(self.target, "city"), "unknown")

    def test_other_people_survive(self):
        other = split(self.people)[1][0]
        self.p.forget(self.target)
        self.assertEqual(self.p.ask(other, "city"), self.people[other]["city"])


if __name__ == "__main__":
    unittest.main()
