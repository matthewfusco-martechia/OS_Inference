"""Replay public slices and exercise inconsistent records in memory."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import unittest
from unittest.mock import patch


M = runpy.run_path(str(Path(__file__).with_name("review.py")))
review = M["review"]


class Crossover(unittest.TestCase):
    def test_public(self):
        r = review()
        self.assertEqual((r["prompts"],r["fields"],r["matched_g64_ids"]), (8,48,512))
        for profile,correct,exact,stopped in (("g64",28,4,7),("k32",47,7,8),("bf16",46,7,8)):
            s = r["profiles"][profile]
            self.assertEqual((s["correct_positions"],s["exact"],s["correct_stopped"],s["stopped"]),
                             (correct,exact,exact,stopped))
        self.assertEqual((r["k32_bf16_same_through_stop"],r["k32_bf16_same_forced"]), (6,3))
        changed = [(q["first_difference"],q["bf16_gained"],q["bf16_lost"]) for q in r["questions"]
                   if not q["equal_through_stop"]]
        self.assertEqual(changed,[(48,["Elm"],[]),(0,[],["Maple","Elm"])])
        for profile,lengths in (("g64",[21,28,7]),("k32",[28,28,7])):
            self.assertEqual([q["through_stop"] for q in r["fresh_natural"][profile].values()],lengths)
        self.assertFalse(r["timing_eligible"] or r["release_qualified"])
        for field in ("token_ids","visible_text","expected","inputs","command"):
            self.assertNotIn('"'+field+'":',json.dumps(r))

    def test_stop_and_substring(self):
        grade = M["grade"]
        first,stop = [16]*6,[151645]
        gold = {"x":"111111"}
        self.assertTrue(grade(first+stop+57*[17], gold)["correct_stopped"])
        self.assertFalse(grade(first+58*[220],gold)["correct_stopped"])
        self.assertFalse(grade(first+[16]+stop+56*[17],gold)["fields"]["x"])
        self.assertFalse(grade([17]+stop+first+56*[17],gold)["fields"]["x"])
        with self.assertRaises(ValueError):
            grade(first+stop+[17],gold,forced=False)

    def test_poststop_ineligible_but_bound(self):
        ids = [16]*6+[151645]+[17]*57
        row = dict(fields={"x":True},exact=True,correct_positions=1,visible_ids=6,
                   reached_limit=False,predictions_sha256=sha256(M["encode"](ids)).hexdigest())
        ids[-1] = 18
        with self.assertRaisesRegex(ValueError,"predictions_sha256"):
            M["score"](ids,{"x":"111111"},row,False)

    def test_mutations_after_external_digest_check(self):
        original = M["read"]
        for fault in ("prompt","displaced","field","stop","natural","cache","control"):
            def altered(path, pin):
                data = original(path,pin)
                if "k32-02" in path.parts:
                    if path.name=="plan.json":
                        if fault=="prompt":
                            data["jobs"][2]["prompt_file_sha256"]="a"*64
                        if fault=="displaced":
                            data["jobs"][2]["control"]["index"]+=1
                    if path.name=="verified.json":
                        if fault=="field":
                            data["pairs"][1]["candidate"]["fields"]["early"]=False
                        if fault=="stop":
                            data["pairs"][1]["candidate"]["stop_id"]=151643
                if "sharedk32-32704-01" in path.parts and path.name=="03.json":
                    if fault=="natural":
                        data["events"][0]["ids"][0]+=1
                    if fault=="cache":
                        data["events"][0]["cache_sha256"]="0"*64
                if "c-smoke-32704-01" in path.parts and path.name=="00.json" and fault=="control":
                    data["events"][0]["ids"][-1]+=1
                return data
            with self.subTest(fault=fault),patch.dict(review.__globals__,read=altered),self.assertRaises(ValueError):
                review()


if __name__ == "__main__":
    unittest.main()
