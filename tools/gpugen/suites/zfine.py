"""Interpolated depth below 2^-28: planes into D24FS8 with every depth between
2^-11 and 2^-9, where 20e4 steps by 2^-31 to 2^-30, so each pixel shows the
plane value the console holds finer than a D24S8 step (zplane's planes
resolve 2^-28 only through their 16 raised copies).

- 'x k': planes sloping in x only over zplane1's triangle, Z = 2^-10 +
  s (x + 8) 2^-28 at s = 1024, 1000, 1001, 1500.5, 1365.25 and the slopes
  three float vertex depths give.
- 'general k': three random float depths in [1.1 2^-11, 0.9 2^-9] at the
  triangle's vertices.
- 'quads k': the general planes again over a triangle 6 pixels from the
  window's corner, so every quad centre is at another distance from the
  vertices.
"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zplane  # noqa: E402
import zplane1  # noqa: E402

T = zplane1.TRIANGLE
SHIFTED = ((-6, -2), (130, -2), (-6, 98))
LO, HI = 1.1 * 2.0 ** -11, 0.9 * 2.0 ** -9


def f32(v):
    return struct.unpack('>f', struct.pack('>f', v))[0]


def x_plane(s):
    z = [f32(2.0 ** -10 + s * (x + 8) * 2.0 ** -28) for x, _ in T]
    return [(float(x), float(y), zz, 1.0) for (x, y), zz in zip(T, z)]


def general(rng, xy):
    return [(float(x), float(y), f32(rng.uniform(LO, HI)), 1.0)
            for x, y in xy]


def build(suite):
    b = zplane.Builder(suite)
    slopes = [1024.0, 1000.0, 1001.0, 1500.5, 1365.25, 1777.7, 999.99,
              1234.5678]
    for k, s in enumerate(slopes):
        b.test(f'x {k}', zplane.D24FS8, [zplane.draw(x_plane(s))])
    rng = random.Random(0x2F1E)
    planes = [general(rng, T) for _ in range(16)]
    for k, v in enumerate(planes):
        b.test(f'general {k}', zplane.D24FS8, [zplane.draw(v)])
    for k, v in enumerate(planes[:8]):
        xy = [(float(x), float(y), z, w)
              for (x, y), (_, _, z, w) in zip(SHIFTED, v)]
        b.test(f'quads {k}', zplane.D24FS8, [zplane.draw(xy)])
    b.finish()
