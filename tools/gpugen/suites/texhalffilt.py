"""Bilinear filtering of the 16-bit float texture formats with halves of
exponent 31, which the console reads as normal numbers: 16_FLOAT, 16_16_FLOAT
and 16_16_16_16_FLOAT, point, bilinear in one axis and in both, from vertex
shaders, with the vertices and coordinates of texholefmt (see there), and
exp_adjust 2.

Each texture is 256x4 texels, linear, endian none. Its halves are seeded
random, two in five of exponent 31, one in five of exponent 30, one in ten
0x7C00, 0x7FFF, 0xFC00 or 0xFFFF, the rest any value.
"""

import importlib.util
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gpugen  # noqa: E402
import pm4  # noqa: E402
import xenos as x  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'texholefmt_suite', os.path.join(HERE, 'texholefmt.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def half(rng):
    r = rng.random()
    sign = rng.getrandbits(1) << 15
    if r < .4:
        return sign | 31 << 10 | rng.getrandbits(10)
    if r < .6:
        return sign | 30 << 10 | rng.getrandbits(10)
    if r < .7:
        return rng.choice([0x7C00, 0x7FFF, 0xFC00, 0xFFFF])
    return rng.getrandbits(16)


def texture(rng, components):
    data = struct.pack(f'<{base.VERTICES * components}H',
                       *(half(rng) for _ in range(base.VERTICES * components)))
    return base.words_of(data)


def build(suite):
    rng = random.Random(0x16F31)
    suite.set_inputs(base.inputs(), 12)
    move = gpugen.export_copy(3)
    vertex = gpugen.fetch_inputs(12)

    def test(name, texture_name, fmt, filters=base.POINT, coordinates=0,
             **constant):
        words = gpugen.texture_constant(
            fmt, base.WIDTH, base.ROWS, filters=filters, pitch=base.WIDTH,
            endian=pm4.ENDIAN_NONE, **constant)
        fetch = x.tfetch(3, 1 + coordinates, 'xy', base.SLOT,
                         denormalized=True).serialized()
        suite.test(name, gpugen.memexport_shader(
            12, [], [[move]], fetches=vertex + [fetch]),
            fetch_constants={base.SLOT: (words, texture_name)})

    for fname, fmt, components in (('16_FLOAT', 30, 1),
                                   ('16_16_FLOAT', 31, 2),
                                   ('16_16_16_16_FLOAT', 32, 4)):
        suite.add_texture(fname, texture(rng, components))
        test(f'{fname} point', fname, fmt)
        test(f'{fname} bilinear', fname, fmt, base.LINEAR, 1)
        test(f'{fname} bilinear 2d', fname, fmt, base.LINEAR, 2)
    test('16_16_16_16_FLOAT exp_adjust 2', '16_16_16_16_FLOAT', 32,
         exp_adjust=2)
    test('16_16_16_16_FLOAT exp_adjust 2 bilinear', '16_16_16_16_FLOAT', 32,
         base.LINEAR, 1, exp_adjust=2)
