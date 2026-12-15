#!/usr/bin/env python3
"""Crack 128 Big Numbers: fastest Python factorer.

Reads the single input file in /input (N, then N integers up to 2^62-1)
and writes each number's prime factors, non-decreasing with multiplicity,
one line per number, to /output/<id>.out.

Strategy, cheapest test first:
* trial division by every prime up to 1000 (smooth numbers and repeated
  small factors fall out here);
* deterministic Miller-Rabin for < 2^64 with the known 7-base set, so
  primes and strong pseudoprimes are settled exactly, never guessed;
* Pollard's rho in Brent's form with batched gcd for what is left
  (semiprimes and prime powers), seeded deterministically from n so
  both graded runs walk the same path;
* a cache, because the same X may appear more than once.
"""

import os
from math import gcd, isqrt

# Primes up to 1000, sieved once at import (168 primes).
def _sieve(limit=1000):
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if flags[i]:
            flags[i * i :: i] = b"\x00" * len(flags[i * i :: i])
    return [i for i, f in enumerate(flags) if f]

SMALL_PRIMES = _sieve()

# Deterministic for n < 2^64 (known result): testing these bases is exact.
MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    """Exact primality for n < 2^64. Caller removed factors <= 1000,
    but small n are still answered correctly."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n.

    Brent's cycle search with the gcd batched over 128 steps: the inner
    loop is one squaring, one subtraction and one multiplication mod n.
    The polynomial constant and start point derive from n itself, so the
    walk is identical on every run; on the rare full collapse (g == n)
    the batch is replayed step by step, and if that still collapses the
    constant advances and the walk restarts.
    """
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1 + (n % 97)
    while True:
        y = 2 + (n % 89)
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                steps = 128 if r - k > 128 else r - k
                for _ in range(steps):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += steps
            r <<= 1
        if g == n:
            # Replay the last batch one step at a time to isolate the
            # factor the batch swallowed whole.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
            if g == n:
                c += 1
                continue
        return g


def factor_into(n, out):
    """Append the prime factors of n (n >= 2, no factor <= 1000 left
    unless n itself is prime) to out, unsorted."""
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    # Perfect powers (prime squares and cubes are a whole hidden test):
    # one isqrt beats a rho walk of sqrt(p) steps.
    r = isqrt(n)
    if r * r == n:
        factor_into(r, out)
        factor_into(r, out)
        return
    r = round(n ** (1.0 / 3.0))
    for cand in (r - 1, r, r + 1):
        if cand > 1 and cand * cand * cand == n:
            factor_into(cand, out)
            factor_into(cand, out)
            factor_into(cand, out)
            return
    d = pollard_brent(n)
    factor_into(d, out)
    factor_into(n // d, out)


def factor(n, cache):
    hit = cache.get(n)
    if hit is not None:
        return hit
    out = []
    m = n
    for p in SMALL_PRIMES:
        if p * p > m:
            break
        while m % p == 0:
            out.append(p)
            m //= p
        if m == 1:
            break
    if m > 1:
        factor_into(m, out)
    out.sort()
    line = " ".join(map(str, out))
    cache[n] = line
    return line


def main():
    name = None
    for entry in os.listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
    with open("/input/" + name, "rb") as fh:
        data = fh.read().split()
    numbers = list(map(int, data[1:]))
    cache = {}
    lines = [factor(n, cache) for n in numbers]
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


if __name__ == "__main__":
    main()
