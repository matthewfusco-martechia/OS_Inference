"""Independent CPU reference for the four ordered K16 basis products."""
from hashlib import sha256
import struct


def require(ok):
    if not ok:
        raise ValueError("Invalid mixed-operand geometry")


def operand(lane, index):
    # Within a 16-square, 4 adjacent channels on two rows eight apart.
    require(0 <= lane < 32 and 0 <= index < 32)
    panel, i = divmod(index, 8)
    row = ((lane & 16) >> 2) + ((lane >> 1) & 3) + 8*(i//4)
    col = 16*panel + (lane & 8) + 4*(lane & 1) + i%4
    return row, col


def abi():
    # Rows of B are scaled basis vectors. Their scales and the scale of A
    # change at each K16. All FP32 prefixes are exact integer multiples.
    h = sha256()
    for thread in range(128):
        group, lane = divmod(thread, 32)
        coeff = 0
        for step in range(4):
            coeff += (step+1) * (1 << step)
            for i in range(32):
                row, col = operand(lane, i)
                source = 1 + row*16 + col%16
                value = (source * coeff) << (8*group + 9*(col//16))
                h.update(struct.pack("<f",value))
    return h.hexdigest()


def verify(k, step_order=(0,1,2,3), stride=72, bank=4608):
    require(k in (5120,17408) and stride==72 and bank==64*stride)
    for n in (16,64):
        actual = {operand(lane,i) for lane in range(32) for i in range(n//2)}
        require(actual == {(i,j) for i in range(16) for j in range(n)})
    # Every live right operand address is the same as in the two N32 calls.
    for base in (0,bank):
        regular = [base + stride*row + 16*s + k0
                   for s in step_order for row in range(64) for k0 in range(16)]
        owned = []
        for s in range(4):
            for j in (0,2):
                for f in (j,j+1):
                    for lane in range(32):
                        for i in range(8):
                            r,c = operand(lane,i)
                            owned.append(base + stride*(16*f+r) + 16*s + c)
        require(len(set(regular))==4096 and max(regular)<base+bank and sorted(regular)==sorted(owned))
    seen = [64*tile + 16*s for tile in range(k//64) for s in step_order]
    require(seen == list(range(0,k,16)))
    return len(seen)


if __name__=="__main__":
    for k in (5120,17408):
        print(k,verify(k))
    print(abi())
