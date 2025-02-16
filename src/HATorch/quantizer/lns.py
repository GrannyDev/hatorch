from qfunctionnal import NumberFormat

# TODO: 0, infinity, Nan ?
class LNS(NumberFormat):
    def __init__(self, base: float, msb: int, lsb: int):
        assert base > 0
        assert msb > lsb
        self.msb = msb
        self.lsb = lsb
        self.base = base

    def bits(self) -> int:
        sfix_bits = self.msb - self.lsb + 1
        return sfix_bits + 1 # sign bit
    
    def __str__(self):
        return f"LNS({self.base}, {self.msb}, {self.lsb})"