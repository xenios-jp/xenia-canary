"""PsParamGen.zw where the barycentric is an exact binary fraction, with
the pixel suite's shaders and output layout: right triangles (x0, y0),
(x0 + a, y0), (x0, y0 + b), the right angle first, so I = (x + 1/2 - x0') / a
with x0' = x0 + 1/2, exact at every pixel whose numerator the odd part of a
divides. One triangle per band of 8 rows, a = 12, 20, 24, 28, 36, 44, 52 and
60 from the top, attribute one-hot by the vertex's place and W = the band.

- b k: every band with the other leg b (8, 7, 6, 5, 4.0625), at x0 = -0.5.
- moved: b = 8 one pixel right; sub: b = 8, 1/16 right; low: b = 8, 1/16
  down (I unchanged, J moved).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pixel  # noqa: E402
import pm4  # noqa: E402

LEGS = (12, 20, 24, 28, 36, 44, 52, 60)


def bands(b, dx=0.0, dy=0.0):
    vertices = []
    for band, a in enumerate(LEGS):
        x0, y0 = -0.5 + dx, 8 * band - 0.5 + dy
        for k, p in enumerate(((x0, y0), (x0 + a, y0), (x0, y0 + b))):
            attribute = [0.0, 0.0, 0.0, float(band)]
            attribute[k] = 1.0
            vertices.append(pixel.vertex(p, attribute))
    return vertices


BLOCKS = [(f'b {b:g}', pm4.PRIM_TRIANGLE_LIST, bands(b))
          for b in (8.0, 7.0, 6.0, 5.0, 4.0625)]
BLOCKS += [('moved', pm4.PRIM_TRIANGLE_LIST, bands(8.0, dx=1.0)),
           ('sub', pm4.PRIM_TRIANGLE_LIST, bands(8.0, dx=1 / 16)),
           ('low', pm4.PRIM_TRIANGLE_LIST, bands(8.0, dy=1 / 16))]


def build(suite):
    draws = pixel.set_blocks(suite, BLOCKS)
    probe = pixel.Probe()
    for name, _, _ in BLOCKS:
        probe.test(suite, name, draws[name])
