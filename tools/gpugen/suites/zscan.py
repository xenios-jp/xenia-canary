"""Interpolated depth to 2^-36 through a constant polygon offset: four planes
with every depth in [2^-10, 2^-9), one triangle per quarter of the window,
drawn into D24FS8 (steps of 2^-30 there) with front offsets j 2^-36 for j =
0 to 63, so the offset at which each pixel's word steps tells its depth to
2^-36 within the step. 'plain' draws them without the offset enabled.
"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zplane  # noqa: E402

LO, HI = 1.05 * 2.0 ** -10, 0.95 * 2.0 ** -9
STEPS = 64
UNIT = 2.0 ** -36


def f32(v):
    return struct.unpack('>f', struct.pack('>f', v))[0]


def triangles():
    rng = random.Random(0x5CA7)
    out = []
    for q in range(4):
        x0, y0 = 32 * (q % 2) - 0.5, 16 * (q // 2) - 0.5
        xy = ((x0, y0), (x0 + 32, y0), (x0, y0 + 16)) if q % 2 == 0 else \
            ((x0 + 32, y0), (x0 + 32, y0 + 16), (x0, y0 + 16))
        out.append([(float(x), float(y), f32(rng.uniform(LO, HI)), 1.0)
                    for x, y in xy])
    return out


def build(suite):
    b = zplane.Builder(suite)
    ts = triangles()
    b.test('plain', zplane.D24FS8, [zplane.draw(t) for t in ts])
    for j in range(STEPS):
        o = j * UNIT
        b.test(f'offset {j}', zplane.D24FS8,
               [zplane.draw(t, offset=(0.0, o, 0.0, o)) for t in ts])
    b.finish()
