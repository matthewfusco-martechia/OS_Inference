"""Reserved synthetic answers and adversarial inputs, entirely on CPU."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest

h = runpy.run_path(str(Path(__file__).with_name("heldout.py")))


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = h["Heldout"](TOKENIZER)

    def ids(self,text,stop=151645):
        row = self.study.tok.encode(text,add_special_tokens=False).ids
        self.assertLess(len(row),64)
        return row+[stop]*(64-len(row))

    def test_read_all_cases(self):
        pairs = []
        for j in self.study.jobs:
            run = self.ids(" ".join(j["expected"]),151643)
            score,_,_ = self.study.score(j,run)
            self.assertTrue(score["exact"] and score["format_ok"] and score["stopped"])
            self.assertFalse(score["foreign_markers"])
            pairs.append(dict(control=score,candidate=score,name=j["name"]))
        docs = h["crossover"](self.study.jobs,pairs)
        self.assertEqual(len(docs),4)
        self.assertTrue(all(d["candidate"]["total"]==4 for d in docs))
        with self.assertRaises(ValueError):
            h["crossover"](self.study.jobs,pairs+pairs[:1])

    def test_positions(self):
        p = self.study
        j = p.jobs[0]
        text = p.tok.decode(p.lib["parse"](p.files[j["name"]]))
        field, = j["fields"]
        code, = j["expected"]
        changed = text.replace(code,"000000")
        observed,_ = h["extract"](changed,j["kind"])
        self.assertEqual(observed[field],"000000")
        with self.assertRaises(ValueError):
            h["extract"](text.replace("Station "+field,"Station Oak"),j["kind"])
        with self.assertRaises(ValueError):
            p.score(dict(j,expected=["000000"]),self.ids(code))
        with self.assertRaises(ValueError):
            p.score(j,self.ids(code)[:-1])
        with self.assertRaises(ValueError):
            p.score(j,[True]*64)

    def test_omissions_and_extra_text(self):
        p = self.study
        for j in (p.jobs[0],p.jobs[16],p.jobs[18]):
            text = " ".join(j["expected"])
            label = p.score(j,self.ids("Answer: "+text))[0]
            self.assertTrue(all(label["fields"].values()))
            self.assertFalse(label["exact"] or label["format_ok"])
            repeated = p.score(j,self.ids(text+" "+j["expected"][0]))[0]
            self.assertFalse(repeated["exact"] or repeated["format_ok"])
            partial = p.score(j,self.ids(text[:-1],198))[0]
            self.assertFalse(partial["exact"] or partial["stopped"])
            no_answer = p.score(j,[151645]+self.ids(text)[:63])[0]
            self.assertFalse(no_answer["exact"] or no_answer["visible"])
        j = p.jobs[17]
        short = p.score(j,self.ids("123 "+" ".join(j["expected"])))[0]
        self.assertTrue(all(short["fields"].values()))
        self.assertFalse(any(short["raw_slot_correct"].values()))
        self.assertFalse(short["format_ok"])

    def test_other_ticket_after_stop(self):
        p = self.study
        j,k = p.jobs[-2:]
        stream = self.ids(" ".join(j["expected"]))
        stream[-6:] = p.tok.encode(k["ticket"],add_special_tokens=False).ids
        item = p.score(j,stream)[0]
        self.assertTrue(item["exact"] and item["foreign_markers"])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=["heldout_test"])
