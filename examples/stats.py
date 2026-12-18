# Python example: class, list indexing, chained comparison, break/continue, **
OFFSET = 10


class Accumulator:
    def __init__(self, base: int, mult: int):
        self.base = base
        self.mult = mult

    def compute(self, x: int) -> int:
        return self.base + x * self.mult


def main() -> int:
    data = [3, 7, 11, 5, 2]
    total = 0
    for i in range(len(data)):
        val = data[i]
        if val == 11:
            continue
        if 0 <= val < 10:
            total += val
    acc = Accumulator(OFFSET, 2)
    # filtered sum: 3 + 7 + 5 + 2 = 17 -> acc.compute(17) = 10 + 34 = 44; 2**3 = 8 -> 52
    res = acc.compute(total) + (2 ** 3)
    print(res)
    return res
