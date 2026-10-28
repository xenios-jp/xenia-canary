"""The 16-bit float texture formats over every 16-bit value: 16_FLOAT,
16_16_FLOAT and 16_16_16_16_FLOAT point sampled from vertex shaders, with the
textures and vertices of texholeexp (see there): component 0 of test q (0-3)
holds the values 4 i + q, so the four 16_FLOAT tests cover all 65536, and the
other components a pseudo-random bijection of them. 16_FLOAT q0 is also read
signed and with the integer number format.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gpugen  # noqa: E402
import pm4  # noqa: E402
import xenos as x  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'texholeexp_suite', os.path.join(HERE, 'texholeexp.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def build(suite):
    suite.set_inputs(base.inputs(), 4)
    move = gpugen.export_copy(3)
    vertex = gpugen.fetch_inputs(4)
    fetch = x.tfetch(3, 1, 'xy', base.SLOT, denormalized=True).serialized()
    shader = gpugen.memexport_shader(4, [], [[move]],
                                     fetches=vertex + [fetch])

    def test(name, texture_name, fmt, **constant):
        words = gpugen.texture_constant(
            fmt, base.WIDTH, base.ROWS, pitch=base.WIDTH,
            endian=pm4.ENDIAN_NONE, **constant)
        suite.test(name, shader,
                   fetch_constants={base.SLOT: (words, texture_name)})

    for q in range(4):
        suite.add_texture(f'16 q{q}', base.texture(1, q))
        test(f'16_FLOAT q{q}', f'16 q{q}', 30)
    test('16_FLOAT signed q0', '16 q0', 30, sign=base.SIGNED)
    test('16_FLOAT integer q0', '16 q0', 30, num_format=1)
    suite.add_texture('16_16 q0', base.texture(2, 0))
    test('16_16_FLOAT q0', '16_16 q0', 31)
    suite.add_texture('16_16_16_16 q0', base.texture(4, 0))
    test('16_16_16_16_FLOAT q0', '16_16_16_16 q0', 32)
