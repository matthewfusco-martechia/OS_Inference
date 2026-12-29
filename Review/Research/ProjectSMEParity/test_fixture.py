"""Check the wire and lane map without invoking the native command."""
import hashlib
from pathlib import Path
import runpy
import struct
import unittest

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE / "fixture.py"))
DATA, EXPECTED = F["mapping"]()


def pair_oracle(*, clear=False, swap=False, reverse_b=False):
    # Read the two raw BF16 planes, independently emulate pair-lane addresses,
    # and evaluate only the exact integer values in the orientation fixture.
    output = bytearray()
    tiles = [[[0] * 16 for _ in range(16)] for _ in range(2)]
    for t in range(3):
        if clear:
            tiles = [[[0] * 16 for _ in range(16)] for _ in range(2)]
        words = struct.unpack_from("<768H", DATA, t*1536)
        values = [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words]
        if any(x != int(x) or abs(x) > 116 for x in values):
            raise ValueError("outside exact fixture")
        for k in range(0, 16, 2):
            left = [int(values[16*(i//2)+k+i%2]) for i in range(32)]
            right = [int(values[256+16*(i//2)+k+(i%2 ^ reverse_b)]) for i in range(64)]
            for tile in range(2):
                for r in range(16):
                    for c in range(16):
                        j = 32*(tile ^ swap) + 2*c
                        tiles[tile][r][c] += (left[2*r]*right[j] +
                                              left[2*r+1]*right[j+1])
        for r in range(16):
            output += struct.pack("<32f", *(tiles[0][r] + tiles[1][r]))
    return bytes(output)


class Contract(unittest.TestCase):
    def test_pins(self):
        for payload, pin in (
            ((HERE/"sme.cpp").read_bytes(),
             "b2f99ffc1c862fa6d34d6055e6410b07c3a35a1712e760f077cf711fa377633a"),
            ((HERE/"fixture.py").read_bytes(),
             "d07b6088d74917da88df4fa9607b81589eef82395a839d4691637e60cd575c7c"),
            (DATA, "612f1994a9e62ce428849884cd8e3e512d72ab23fe90f2f5e264ecb04481c894"),
            (EXPECTED, "c2b30338cbb6a7996e637b165b9b0f5a582d5fcca8f70c23182add4d93a25c72"),
        ):
            self.assertEqual(hashlib.sha256(payload).hexdigest(), pin)

    def test_two_tiles(self):
        self.assertEqual((len(DATA),len(EXPECTED)), (4608,6144))
        F["check"](pair_oracle())
        self.assertEqual([struct.unpack_from("<f",EXPECTED,2048*t)[0] for t in range(3)],
                         [-57, -127, -133])

    def test_reject_misrouting(self):
        for broken in (pair_oracle(clear=True),pair_oracle(swap=True),
                       pair_oracle(reverse_b=True),EXPECTED[:-1],EXPECTED+b"\0"):
            with self.assertRaises(ValueError):
                F["check"](broken)

    def test_word_equality(self):
        mutated = bytearray(EXPECTED)
        zeros = [i for i in range(0,len(mutated),4) if mutated[i:i+4] == bytes(4)]
        mutated[zeros[0]+3] ^= 0x80
        with self.assertRaises(ValueError):
            F["check"](bytes(mutated))
        with self.assertRaises(ValueError):
            F["bf16"](257)


if __name__ == "__main__":
    unittest.main()
