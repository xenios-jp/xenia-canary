"""Float10 blend source, destination and constant boundary sweeps.

Both guest float10 formats run the existing nine blend modes. Source and
initial destination sweeps cross special float32 bit patterns with finite
anchors. The constant sweep changes all four blend constants per pixel row.
Values use rb's existing texture-fetch/export shader, so a nonfinite result
is an end-to-end observation, not an assumption about shader NaN handling.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blend  # noqa: E402
import gpugen  # noqa: E402
import rb  # noqa: E402
import rbdraw  # noqa: E402


f2w = gpugen.f2w
SPECIALS = (
    0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
    0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
    0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF,
    f2w(32.0) - 1, f2w(32.0), f2w(32.0) + 1,
    f2w(-32.0) - 1, f2w(-32.0), f2w(-32.0) + 1,
    f2w(31.875), f2w(32767 / 1024), f2w(64.0), f2w(-64.0),
    0x7F7FFFFF, 0xFF7FFFFF, f2w(0.5 / 1024), f2w(-0.5 / 1024),
    f2w(1.5 / 1024), f2w(-1.5 / 1024))
ANCHORS = tuple(map(f2w, (0.0, 0.25, 0.5, 1.0, 2.0, -1.0, 16.0, 31.875)))


def build(suite):
    shapes = rbdraw.Shapes()
    count = rb.WIDTH * rb.HEIGHT
    for sweep in ('source', 'destination', 'constant'):
        source, destination = [], []
        for i in range(count):
            for c in range(4):
                special = SPECIALS[(i + 7 * c) % len(SPECIALS)]
                anchor = ANCHORS[(i // len(SPECIALS) + c) % len(ANCHORS)]
                source.append(special if sweep == 'source' else anchor)
                destination.append(special if sweep == 'destination' else
                                   ANCHORS[(i // len(SPECIALS) + c + 3) %
                                           len(ANCHORS)])
        suite.add_texture(f'{sweep} source', source)
        suite.add_texture(f'{sweep} destination', destination)

    for fmt in (3, 12):
        state = rb.registers(fmt, mode_cntl=gpugen.MODE_CNTL)
        resolve = gpugen.resolve_registers(rb.WIDTH, rb.HEIGHT, 32, 8, 7)
        for sweep in ('source', 'destination', 'constant'):
            for mode, control in blend.MODES:
                passes = [([('RB_BLENDCONTROL0', [blend.NO_BLEND])],
                           rb.fetch(f'{sweep} destination'), rb.RECT_DRAW)]
                if sweep == 'constant':
                    # Each of 32 rows uses a different constant bit pattern,
                    # rotated across RGBA to exercise independent factors.
                    for row in range(rb.HEIGHT):
                        registers = [
                            ('RB_BLENDCONTROL0', [control]),
                            ('RB_BLEND_RED', [SPECIALS[(row + 7 * c) %
                                                       len(SPECIALS)]
                                              for c in range(4)])]
                        draw = shapes.pixels(row * rb.WIDTH, rb.WIDTH)
                        if row + 1 < rb.HEIGHT:
                            passes.append((registers,
                                           rb.fetch(f'{sweep} source'), draw))
                else:
                    registers = [('RB_BLENDCONTROL0', [control]),
                                 ('RB_BLEND_RED', list(map(f2w, blend.CONSTANT)))]
                    draw = rb.RECT_DRAW
                rb.test(suite, f'format{fmt} {sweep} {mode}', f'{sweep} source',
                        state, resolve, draw=draw, passes=passes,
                        after_passes=registers)
    suite.set_inputs(shapes.inputs, 2)
