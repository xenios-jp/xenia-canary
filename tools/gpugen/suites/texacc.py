"""The precision of bilinear filtering beyond 8_8_8_8, from vertex shaders:
2D blends at every 1/64 weight (texholebil's 2D weights are multiples of
1/8, which can't tell a 1/64 sum from a 1/256 one), and 1D blends across
each field's midpoint (where the conversion's extra half could start).

Every texture is 256x4 texels, linear, endian none (texels little-endian):
rows 0 to 2 random, row 3 alternating texels with every field at 2^(b-1) - 1
and at 2^(b-1). Vertex v (1024):
- r1 = (x + 3/2 + (wx + 1/2) / 64, 3/2 + (wy + 1/2) / 64), x = v % 254, wx
  and wy random: texels x + 1 and x + 2 of rows 1 and 2, weights wx and wy;
- r2 = (k + 1/2 + (w + 1/2) / 64, 7/2), k = v // 64, w = v % 64: texels k
  and k + 1 of row 3 at every weight, so pairs (2^(b-1) - 1, 2^(b-1)) blend
  up and down across the midpoint.
Each test exports the fetched float4.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpugen  # noqa: E402
import pm4  # noqa: E402
import xenos as x  # noqa: E402

SLOT = 1
WIDTH, ROWS = 256, 4
VERTICES = 1024
LINEAR = (1, 1, 0)
UNSIGNED, SIGNED = 0, 1
f2w = gpugen.f2w

# name -> (TextureFormat, bits of each field from the low bit)
FORMATS = {
    '8': (2, (8,)),
    '8_8': (10, (8, 8)),
    '8_8_8_8': (6, (8, 8, 8, 8)),
    '16': (24, (16,)),
    '16_16': (25, (16, 16)),
    '16_16_16_16': (26, (16, 16, 16, 16)),
    '5_6_5': (4, (5, 6, 5)),
    '6_5_5': (5, (5, 5, 6)),
    '1_5_5_5': (3, (5, 5, 5, 1)),
    '4_4_4_4': (15, (4, 4, 4, 4)),
    '8_8_8_8_AS_16_16_16_16': (50, (8, 8, 8, 8)),
    '2_10_10_10_AS_16_16_16_16': (54, (10, 10, 10, 2)),
    '10_11_11_AS_16_16_16_16': (55, (11, 11, 10)),
    '11_11_10_AS_16_16_16_16': (56, (10, 11, 11)),
}


def inputs():
    rng = random.Random(0xACC)
    words = []
    for v in range(VERTICES):
        col = v % (WIDTH - 2)
        wx, wy = rng.randrange(64), rng.randrange(64)
        k, w = divmod(v, 64)
        words += [f2w(col + 1.5 + (wx + .5) / 64), f2w(1.5 + (wy + .5) / 64),
                  0, 0, f2w(k + .5 + (w + .5) / 64), f2w(3.5), 0, 0]
    return words


def pack(bits, values):
    word, shift = 0, 0
    for n, value in zip(bits, values):
        word |= value << shift
        shift += n
    return word


def texture(rng, bits):
    size = (sum(bits) + 7) // 8
    texels = [rng.getrandbits(8 * size) for _ in range(3 * WIDTH)]
    low = pack(bits, [(1 << (n - 1)) - 1 for n in bits])
    high = pack(bits, [1 << (n - 1) for n in bits])
    texels += [high if i % 2 else low for i in range(WIDTH)]
    data = b''.join(t.to_bytes(size, 'little') for t in texels)
    data += bytes(-len(data) % 4)
    return [int.from_bytes(data[i:i + 4], 'big')
            for i in range(0, len(data), 4)]


def build(suite):
    rng = random.Random(0xACC1)
    suite.set_inputs(inputs(), 8)
    vertex = gpugen.fetch_inputs(8)
    move = gpugen.export_copy(3)

    def test(name, fname, fmt, register, sign):
        words = gpugen.texture_constant(
            fmt, WIDTH, ROWS, filters=LINEAR, pitch=WIDTH,
            endian=pm4.ENDIAN_NONE, sign=sign)
        fetch = x.tfetch(3, register, 'xy', SLOT,
                         denormalized=True).serialized()
        suite.test(name, gpugen.memexport_shader(
            8, [], [[move]], fetches=vertex + [fetch]),
            fetch_constants={SLOT: (words, fname)})

    for fname, (fmt, bits) in FORMATS.items():
        suite.add_texture(fname, texture(rng, bits))
        test(f'{fname} unsigned 2d', fname, fmt, 1, UNSIGNED)
        test(f'{fname} signed 2d', fname, fmt, 1, SIGNED)
        test(f'{fname} unsigned midpoint', fname, fmt, 2, UNSIGNED)
