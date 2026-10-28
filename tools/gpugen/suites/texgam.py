"""Gamma textures from vertex shaders: where degamma sits relative to the
bilinear filter, and 16_16_16_16 GAMMA over every 16-bit value.

Vertex v (1024) fetches its inputs:
- r1.xy unnormalized (k + v / 64 + 1/2 + 1/128, 1/2), k = v // 64: between
  texels 2k and 2k + 1 of a 32x1 8_8_8_8 texture of random bytes, with
  filter weight v % 64 (in 1/64), so each lane blends a random pair of bytes
  at every weight.
- r1.zw unnormalized (v % 32 + 1/2, v // 32 + 1/2): texel v of a 32x32
  16_16_16_16 texture whose texel t holds 16-bit values 4t + c + 4096 n in
  its components c = 0..3 (texture n of 16), so the sixteen 'all values'
  tests together read each 16-bit value once.
Textures are linear, 8in32, little-endian texels.
"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpugen  # noqa: E402
import xenos as x  # noqa: E402

SLOT = 1
VERTICES = 1024
LINEAR = (1, 1, 0)
GAMMA = 3
f2w = gpugen.f2w


def inputs():
    words = []
    for v in range(VERTICES):
        k = v // 64
        pair = k + v / 64 + 0.5 + 1 / 128
        words += [f2w(c) for c in (pair, 0.5, v % 32 + 0.5, v // 32 + 0.5)]
    return words


def rows(*texel_rows):
    return gpugen.texture_words(*texel_rows, swap=True)


def build(suite):
    suite.set_inputs(inputs(), 4)
    rng = random.Random(0x6A3)
    suite.add_texture('pairs', rows(bytes(rng.getrandbits(8)
                                          for _ in range(32 * 4))))
    for n in range(16):
        suite.add_texture(f'values {n}', rows(b''.join(
            struct.pack('<4H', *[4 * t + c + 4096 * n for c in range(4)])
            for t in range(1024))))
    vertex = gpugen.fetch_inputs(4)

    def pairs(name, sign):
        fetch = x.tfetch(5, 1, 'xy', SLOT, denormalized=True).serialized()
        suite.test(name, gpugen.memexport_shader(
            4, [], [[gpugen.export_copy(5)]], fetches=vertex + [fetch]),
            fetch_constants={SLOT: (gpugen.texture_constant(
                6, 32, filters=LINEAR, sign=sign), 'pairs')})

    pairs('8888 pairs linear', 0)
    pairs('8888 gamma pairs linear', GAMMA)
    fetch = x.tfetch(5, 1, 'zw', SLOT, denormalized=True).serialized()
    for n in range(16):
        suite.test(f'16_16_16_16 gamma all values {n}', gpugen.memexport_shader(
            4, [], [[gpugen.export_copy(5)]], fetches=vertex + [fetch]),
            fetch_constants={SLOT: (gpugen.texture_constant(
                26, 32, 32, pitch=32, sign=GAMMA), f'values {n}')})
