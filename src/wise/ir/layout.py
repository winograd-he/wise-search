#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 layout.py
# dir  := .
# kid  :=

from dataclasses import dataclass
import math
from typing import Iterator

@dataclass(frozen=True)
class Layout:
    C: int
    H: int
    W: int
    C_real: int | None = None
    H_real: int | None = None
    W_real: int | None = None
    batchsize: tuple[int, int, int] = (1, 1, 1)
    tilesize: tuple[int, int] = (1, 1)
    gap: tuple[int, int] = (1, 1)

    def __post_init__(self):
        if self.C_real is None:
            object.__setattr__(self, 'C_real', self.C)
        if self.H_real is None:
            object.__setattr__(self, 'H_real', self.H)
        if self.W_real is None:
            object.__setattr__(self, 'W_real', self.W)

        if self.C <= 0 or self.H <= 0 or self.W <= 0:
            raise ValueError(
                f"C/H/W must all be > 0, got C={self.C}, H={self.H}, W={self.W}"
            )
        if self.C_real <= 0 or self.H_real <= 0 or self.W_real <= 0:
            raise ValueError(
                "C_real/H_real/W_real must all be > 0, got "
                f"C_real={self.C_real}, H_real={self.H_real}, W_real={self.W_real}"
            )
        if self.C_real > self.C or self.H_real > self.H or self.W_real > self.W:
            raise ValueError(
                "C_real/H_real/W_real must be <= C/H/W, got "
                f"C_real={self.C_real}, H_real={self.H_real}, W_real={self.W_real}, "
                f"C={self.C}, H={self.H}, W={self.W}"
            )
        if any(value <= 0 for value in self.batchsize):
            raise ValueError(f"batchsize must contain positive integers, got {self.batchsize}")
        if any(value <= 0 for value in self.tilesize):
            raise ValueError(f"tilesize must contain positive integers, got {self.tilesize}")
        if any(value <= 0 for value in self.gap):
            raise ValueError(f"gap must contain positive integers, got {self.gap}")
        if self.H % self.tilesize[0] != 0 or self.W % self.tilesize[1] != 0:
            raise ValueError(
                f"H/W must be divisible by tilesize, got H={self.H}, W={self.W}, tilesize={self.tilesize}"
            )
        gap_prod = math.prod(self.gap)
        if self.C % gap_prod != 0:
            raise ValueError(f"C must be divisible by gap product, got C={self.C}, gap={self.gap}")

    @property
    def B(self) -> int:
        return math.prod(self.batchsize)


def enumerate_layouts(
    B: int,
    C: int,
    H: int,
    W: int,
    *,
    C_real: int | None = None,
    H_real: int | None = None,
    W_real: int | None = None,
) -> Iterator[Layout]:
    def divisors(n: int) -> list[int]:
        out = set()
        for i in range(1, math.isqrt(n) + 1):
            if n % i == 0:
                out.add(i)
                out.add(n // i)
        return sorted(out)


    def factor_triples(n: int) -> Iterator[tuple[int, int, int]]:
        """
        ordered triples (a, b, c) with a*b*c = n
        """
        for a in divisors(n):
            n2 = n // a
            for b in divisors(n2):
                c = n2 // b
                yield (a, b, c)

    def possible_t(H: int, W: int) -> list[int]:
        """
        enumerate t such that t^2 divides both H and W
        """
        out = []
        for t in range(1, math.isqrt(min(H, W)) + 1):
            tt = t * t
            if H % tt == 0 and W % tt == 0:
                out.append(t)
        return out


    def possible_g(C: int) -> list[int]:
        """
        enumerate g such that g^2 divides C
        """
        out = []
        for g in range(1, math.isqrt(C) + 1):
            if C % (g * g) == 0:
                out.append(g)
        return out

    for batchsize in factor_triples(B):
        for t in possible_t(H, W):
            for g in possible_g(C):
                yield Layout(
                    C=C,
                    H=H,
                    W=W,
                    C_real=C_real,
                    H_real=H_real,
                    W_real=W_real,
                    batchsize=batchsize,
                    tilesize=(t, t),
                    gap=(g, g),
                )
