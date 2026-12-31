from pathlib import Path
import runpy
import struct
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import split
import tile


class TestTile(unittest.TestCase):
    def test_integer_cross_check(self):
        source = "Research/RelayOutcome/reconstruct.py"
        tile.checked(source,"ad2e100d4765bbbf9e59abdc0795e0d586b19f02f2d84db8baabd1fd47da7627")
        first = runpy.run_path(str(tile.ROOT/source))["first_panel"]
        raw = tile.original_tile()
        oracle,bound = tile.scalar(raw)
        self.assertEqual((len(raw),len(oracle),bound),(1536,2048,1252631))
        self.assertEqual(oracle[:4].hex(),"a023873d")
        for i,(bits,) in enumerate(struct.iter_unpack("<I",oracle)):
            self.assertEqual(f"{bits:08x}",first(*divmod(i,32))["scalar_fp32"])

    def test_failed_role_not_helper(self):
        result = tile.report()
        self.assertEqual(result["observed_low_byte"],dict(role_control="80",relay="a0"))
        self.assertEqual(result["scalar_first_fp32"],"3d8723a0")
        for key in ("role_word_agreement","relay_tile","role_control_tile","original_helper_measurement"):
            self.assertIsNone(result[key])
        self.assertFalse(result["device_eligible"] or result["timing_eligible"])

    def test_partial_byte_does_not_identify_word(self):
        target,_ = tile.scalar(tile.original_tile())
        other = target[:1]+bytes([target[1]^1])+target[2:]
        self.assertEqual(other[0],target[0])
        self.assertEqual(tile.compare_words(other,target),dict(different=1,first_rc=(0,0)))
        for invalid in (other[:1],other[:-1],other+b"x",struct.pack("<f",float("nan"))+other[4:]):
            with self.assertRaises(ValueError):
                tile.compare_words(invalid,target)
        # Sign bits count even for zero in future supplied blocks.
        self.assertEqual(tile.compare_words(bytes(2048),bytes(2047)+b"\x80")["first_rc"],(15,31))

    def test_source_and_input_drift(self):
        raw = tile.original_tile()
        for wrong in (raw[512:]+raw[:512],raw[:-1],raw+b"x"):
            with self.assertRaises(ValueError):
                tile.scalar(wrong)
        src = {p:tile.checked(p,h).decode() for p,h in tile.PINS.items()}
        for name,before,after in (("capture.mm","MTLLanguageVersion4_0","MTLLanguageVersion3_1"),
                                  ("build.sh","-O3","-O2"),
                                  ("capture.metal","av[i]","av[0]")):
            key = tile.PARITY+name
            with self.assertRaises(ValueError):
                tile.verify_capture(src|{key:src[key].replace(before,after)})

    def test_union(self):
        commands = [(1,0,9),(1,1,5),(2,8,11),(3,15,19)]
        self.assertEqual(split.bounds(commands,{1}),(8,9))
        self.assertEqual(split.bounds(commands,{1,2}),(11,11))
        self.assertEqual(split.bounds(commands,{1,2,3}),(15,15))
        with self.assertRaises(ValueError):
            split.union([(7,6)])

    def test_profiles(self):
        profiles = split.report()
        for n,times in ((8192,(6991602498,7092476499)),(32704,(27035575735,27613909528))):
            profile = profiles[n]["separate_dictionary"]
            bounds = profile["exclusive_inclusive_ns"]
            self.assertEqual(bounds["projections"],times)
            self.assertGreater(bounds["ffn"][0],bounds["attention"][1])
            self.assertLess(bounds["joint"][1],profile["profile_ns"])
            self.assertLessEqual(bounds["joint"][1],sum(bounds[k][1] for k in ("projections","attention")))
            self.assertNotEqual(float(profiles[n]["ac02_mean_s"]["current"]),profile["profile_ns"]/1e9)
            self.assertEqual(bounds["gate_up"][0]>bounds["attention"][1],n==8192)


if __name__=="__main__":
    unittest.main()
