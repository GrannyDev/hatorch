class NumberFormat:
    def bits(self) -> int:
        r"""Return the number of bits used to represent this number format."""
        raise NotImplemented

    def __str__(self) -> str:
        raise NotImplemented
