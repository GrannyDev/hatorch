from qfunctionnal import NumberFormat

class SFix(NumberFormat):
    def __init__(self, msb: int, lsb: int):
        assert msb > lsb
        self.msb = msb
        self.lsb = lsb

    def bits(self) -> int:
        return self.msb - self.lsb + 1
    
    def __str__(self):
        return f"SFix({self.msb}, {self.lsb})"