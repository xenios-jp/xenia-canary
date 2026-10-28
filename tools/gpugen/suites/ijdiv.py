"""The reciprocal behind PsParamGen.zw (I and J), with the pixel suite's
shaders and output layout.

- legs k: 16 right triangles per test, one per 16x16 cell, the right angle
  at a random 1/16 offset (sx, sy) from the cell's corner pixel and legs a
  and b random multiples of 1/16 from 6 to 16 - sx and 16 - sy, attribute
  one-hot by the vertex's place in the draw and W = the triangle's number.
  I = (x + 1/2 - sx) / a and J = (y + 1/2 - sy) / b at every covered pixel
  bound the reciprocal of 2A = a b, a different mantissa per triangle.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pixel  # noqa: E402
import pm4  # noqa: E402

TRIANGLES = pm4.PRIM_TRIANGLE_LIST
TESTS = 32


def leg_cells(rng, first):
    vertices = []
    for cell in range(16):
        n = first + cell
        sx, sy = rng.randrange(16), rng.randrange(16)
        a = rng.randrange(96, 256 - sx + 1) / 16
        b = rng.randrange(96, 256 - sy + 1) / 16
        sx, sy = sx / 16, sy / 16
        ox, oy = 16 * (cell % 4) - 0.5 + sx, 16 * (cell // 4) - 0.5 + sy
        corners = ((ox, oy), (ox + a, oy), (ox, oy + b))
        for k, position in enumerate(corners):
            attribute = [0.0, 0.0, 0.0, float(n)]
            attribute[k] = 1.0
            vertices.append(pixel.vertex(position, attribute))
    return vertices


def blocks():
    rng = random.Random(0x1D1F)
    return [(f'legs {k}', TRIANGLES, leg_cells(rng, 16 * k))
            for k in range(TESTS)]


def build(suite):
    bl = blocks()
    draws = pixel.set_blocks(suite, bl)
    probe = pixel.Probe()
    for name, _, _ in bl:
        probe.test(suite, name, draws[name])
