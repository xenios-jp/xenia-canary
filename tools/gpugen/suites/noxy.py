"""PsParamGen.xy without SQ_CONTEXT_MISC.sc_output_screen_xy, with the pixel
suite's shaders and output layout, each pixel's elements at the index its
attribute's X gives (floored), X = x + 64 y + 1/4 at every pixel center.

- quad: two triangles over the whole window, and reversed (back faces).
- rectangle: the window as one rectangle.
- half: the quad over pixels 0-31 only, and moved 1 pixel right and down.
- points: a point on every pixel, as pixel_probes's grid.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpugen  # noqa: E402
import pixel  # noqa: E402
import pm4  # noqa: E402
import xenos as x  # noqa: E402

N = pixel.WINDOW


def indexed(points):
    return [pixel.vertex(p, (p[0] + N * p[1] + 0.25, p[0], p[1], 1.0))
            for p in points]


def quad(x0, y0, x1, y1):
    a, b, c, d = (x0, y0), (x1, y0), (x0, y1), (x1, y1)
    return [a, b, c, b, d, c]


FULL = quad(-0.5, -0.5, N - 0.5, N - 0.5)
BLOCKS = [
    ('quad', pm4.PRIM_TRIANGLE_LIST, indexed(FULL)),
    ('quad reversed', pm4.PRIM_TRIANGLE_LIST, indexed(FULL[::-1])),
    ('rectangle', pm4.PRIM_RECTANGLE_LIST, indexed(FULL[:3])),
    ('half', pm4.PRIM_TRIANGLE_LIST, indexed(quad(-0.5, -0.5, 31.5, 31.5))),
    ('half moved', pm4.PRIM_TRIANGLE_LIST,
     indexed(quad(0.5, 0.5, 32.5, 32.5))),
    ('points', pm4.PRIM_POINT_LIST,
     [pixel.vertex((i % N, i // N), (i + 0.25, i % N, i // N, 1.0))
      for i in range(N * N)]),
]


def build(suite):
    draws = pixel.set_blocks(suite, BLOCKS)
    probe = pixel.Probe()
    floor = [x.alu(vector_op=x.V_FLOOR, vector_dest=2, vector_mask=0x1,
                   src1=x.r(0, 'x'), src2=x.r(0, 'x'))]
    shader = gpugen.memexport_pixel_shader(
        floor, [pixel.copy(0), pixel.copy(pixel.PARAM_GEN)], x.r(2, 'x'))
    for name, _, _ in BLOCKS:
        probe.test(suite, name, draws[name], pixel.NO_SCREEN_XY, shader)
    probe.test(suite, 'quad window offset', draws['quad'],
               pixel.NO_SCREEN_XY + [('PA_SC_WINDOW_OFFSET', [(8 << 16) | 16])],
               shader)
