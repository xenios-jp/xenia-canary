"""Where PsParamGen.zw (I and J) and smooth attributes come from, with the
pixel suite's shaders and output layout.

- random k: 64 triangles per test, one per 8x8 cell, vertices on the
  1/16 pixel grid within the cell, attribute one-hot by the vertex's place in
  the draw and W = the cell: which vertex I and J are measured from, and
  their precision over many areas.
- random attr k: the same kind of triangles with random attribute values,
  for the interpolation arithmetic.
- right k: right triangles (-0.5, -0.5), (a - 0.5, -0.5), (-0.5, b - 0.5)
  in 16x16 cells, a and b from 1 to 16, so I = (x + 0.5) / a and J =
  (y + 0.5) / b: the divider over every area 2A = a b up to 256.
"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pixel  # noqa: E402
import pm4  # noqa: E402

TRIANGLES = pm4.PRIM_TRIANGLE_LIST


def random_corners(rng):
    while True:
        corners = [(rng.randrange(-8, 121) / 16, rng.randrange(-8, 121) / 16)
                   for _ in range(3)]
        (ax, ay), (bx, by), (cx, cy) = corners
        if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) >= 4:
            return corners


def random_cells(seed, attributes=False):
    rng = random.Random(seed)
    vertices = []
    for cell in range(64):
        ox, oy = 8 * (cell % 8), 8 * (cell // 8)
        for k, (px, py) in enumerate(random_corners(rng)):
            if attributes:
                attribute = [rng.uniform(-100, 100) for _ in range(3)] + \
                    [float(cell)]
            else:
                attribute = [0.0, 0.0, 0.0, float(cell)]
                attribute[k] = 1.0
            vertices.append(pixel.vertex((ox + px, oy + py), attribute))
    return vertices


def right_cells(first):
    vertices = []
    for cell in range(16):
        n = first + cell
        a, b = n % 16 + 1, n // 16 + 1
        ox, oy = 16 * (cell % 4), 16 * (cell // 4)
        corners = ((-0.5, -0.5), (a - 0.5, -0.5), (-0.5, b - 0.5))
        for k, (px, py) in enumerate(corners):
            attribute = [0.0, 0.0, 0.0, float(n)]
            attribute[k] = 1.0
            vertices.append(pixel.vertex((ox + px, oy + py), attribute))
    return vertices


BLOCKS = [(f'random {k}', TRIANGLES, random_cells(0x1A0 + k))
          for k in range(8)]
BLOCKS += [(f'random attr {k}', TRIANGLES, random_cells(0x2B0 + k, True))
           for k in range(4)]
BLOCKS += [(f'right {k}', TRIANGLES, right_cells(16 * k)) for k in range(16)]


def build(suite):
    draws = pixel.set_blocks(suite, BLOCKS)
    probe = pixel.Probe()
    for name, _, _ in BLOCKS:
        probe.test(suite, name, draws[name])
