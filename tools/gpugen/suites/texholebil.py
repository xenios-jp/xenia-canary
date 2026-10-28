"""Bilinear filtering of the texture formats no suite filtered: the widths
that convert by division (2_10_10_10, 10_11_11, 11_11_10, 16-bit), the
4-, 5- and 6-bit fields, the other AS_16 formats, signed and unsigned, and
8-bit formats with swizzles in 2D, from vertex shaders.

Every texture is 256x4 texels, linear, read with endian none (texels
little-endian). Vertex v (1024), x = v % 256, row = v // 256:
- r1 = (x + .5, row + .5): point sampled at texel (x, row), unnormalized;
- r2 = (x + .5 + row / 4, 1.5): between texels x and x + 1 of row 1 (the
  weight 0, 1/4, 1/2 and 3/4 by row), no vertical blend;
- r3 = (x + .5 + row / 4, 1.5 + (x % 2 + 1) / 4 + row / 8): both axes.
Each test exports the fetched float4.

Texel data: seeded random words, the first texels holding each field's
extremes (all zeros, all ones, the sign bit alone, the sign bit clear with
the rest set); 2_10_10_10 holds every 10-bit field value in turn.
"""

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpugen  # noqa: E402
import pm4  # noqa: E402
import xenos as x  # noqa: E402

SLOT = 1
WIDTH, ROWS = 256, 4
VERTICES = WIDTH * ROWS
UNSIGNED, SIGNED = 0, 1
POINT, LINEAR = (0, 0, 0), (1, 1, 0)
f2w = gpugen.f2w

# name -> (TextureFormat, texture, bits of each field from the low bit)
FORMATS = {
    '2_10_10_10': (7, '2_10_10_10', None),
    '10_11_11': (16, '32', (11, 11, 10)),
    '11_11_10': (17, '32', (10, 11, 11)),
    '16': (24, '16', (16,)),
    '16_16': (25, '32', (16, 16)),
    '16_16_16_16': (26, '64', (16, 16, 16, 16)),
    '5_6_5': (4, '16', (5, 6, 5)),
    '6_5_5': (5, '16', (5, 5, 6)),
    '1_5_5_5': (3, '16', (5, 5, 5, 1)),
    '4_4_4_4': (15, '16', (4, 4, 4, 4)),
    '10_11_11_AS_16_16_16_16': (55, '32', (11, 11, 10)),
    '11_11_10_AS_16_16_16_16': (56, '32', (10, 11, 11)),
}


def swizzle(name):
    """The fetch constant swizzle taking each lane from `name`'s component."""
    return sum('XYZW'.index(c) << (3 * i) for i, c in enumerate(name))


# Swizzles of 8_8_8_8 in 2D.
SWIZZLES = ('XYZW', 'ZWXY', 'WZYX', 'XXXX', 'YYYY')


def inputs():
    words = []
    for v in range(VERTICES):
        col, row = v % WIDTH, v // WIDTH
        words += [f2w(col + .5), f2w(row + .5), 0, 0,
                  f2w(col + .5 + row / 4), f2w(1.5), 0, 0,
                  f2w(col + .5 + row / 4),
                  f2w(1.5 + (col % 2 + 1) / 4 + row / 8), 0, 0]
    return words


def field_extremes(bits):
    """Words of the fields `bits` (from the low bit) all at one extreme."""
    words = []
    for pick in (lambda n: 0, lambda n: (1 << n) - 1,
                 lambda n: 1 << (n - 1), lambda n: (1 << (n - 1)) - 1,
                 lambda n: 1, lambda n: (1 << n) - 2):
        word, shift = 0, 0
        for n in bits:
            word |= pick(n) << shift
            shift += n
        words.append(word)
    return words


def random_texels(rng, size, bits):
    """`size`-byte texels, random, after pairs of each extreme so they blend
    with each other and with random texels."""
    texels = [rng.getrandbits(8 * size) for _ in range(VERTICES)]
    extremes = field_extremes(bits)
    for i in range(48):
        texels[i] = extremes[(i // 2) % len(extremes)] if i % 3 else \
            extremes[(i * 5) % len(extremes)]
        texels[WIDTH + i] = extremes[(i + 1) % len(extremes)]
        texels[2 * WIDTH + i] = extremes[(i * 7 + 3) % len(extremes)]
    return b''.join(t.to_bytes(size, 'little') for t in texels)


def fields_texels(rng):
    texels = []
    for i in range(VERTICES):
        r, g, b = i % 1024, (i * 3 + 1) % 1024, (1023 - i * 5) % 1024
        texels.append(r | g << 10 | b << 20 | rng.getrandbits(2) << 30)
    return b''.join(struct.pack('<I', t) for t in texels)


def words_of(data):
    data += bytes(-len(data) % 4)
    return list(struct.unpack(f'>{len(data) // 4}I', data))


def build(suite):
    rng = random.Random(0xB111)
    suite.set_inputs(inputs(), 12)
    textures = {
        '2_10_10_10': fields_texels(rng),
        '16': random_texels(rng, 2, (16,)),
        '32': random_texels(rng, 4, (16, 16)),
        '64': random_texels(rng, 8, (16, 16, 16, 16)),
        '8_8_8_8': random_texels(rng, 4, (8, 8, 8, 8)),
    }
    for name, data in textures.items():
        suite.add_texture(name, words_of(data))
    move = gpugen.export_copy(3)
    vertex = gpugen.fetch_inputs(12)

    def test(name, texture, fmt, filters=POINT, coordinates=0, **constant):
        """coordinates 0: point (r1), 1: horizontal blend (r2), 2: both (r3)"""
        words = gpugen.texture_constant(
            fmt, WIDTH, ROWS, filters=filters, pitch=WIDTH,
            endian=pm4.ENDIAN_NONE, **constant)
        fetch = x.tfetch(3, 1 + coordinates, 'xy', SLOT,
                         denormalized=True).serialized()
        suite.test(name, gpugen.memexport_shader(
            12, [], [[move]], fetches=vertex + [fetch]),
            fetch_constants={SLOT: (words, texture)})

    for fname, (fmt, texture, _) in FORMATS.items():
        for sname, sign in (('unsigned', UNSIGNED), ('signed', SIGNED)):
            test(f'{fname} {sname} point', texture, fmt, sign=sign)
            test(f'{fname} {sname} bilinear', texture, fmt, LINEAR, 1,
                 sign=sign)
            test(f'{fname} {sname} bilinear 2d', texture, fmt, LINEAR, 2,
                 sign=sign)
    # Which lane keeps 1/16 in 2D: 8_8_8_8 swizzled, and the other 8-bit
    # and AS_16 formats.
    for sname in SWIZZLES:
        test(f'8_8_8_8 {sname} bilinear 2d', '8_8_8_8', 6, LINEAR, 2,
             swizzle=swizzle(sname))
    test('8_8_8_8 ZWXY bilinear', '8_8_8_8', 6, LINEAR, 1,
         swizzle=swizzle('ZWXY'))
    test('8_8_8_8 ZWXY signed bilinear 2d', '8_8_8_8', 6, LINEAR, 2,
         sign=SIGNED, swizzle=swizzle('ZWXY'))
    for fname, fmt in (('8', 2), ('8_8', 10), ('8_8_8_8_AS_16_16_16_16', 50)):
        texture = '8_8_8_8' if fmt == 50 else '32'
        for sname, sign in (('unsigned', UNSIGNED), ('signed', SIGNED)):
            test(f'{fname} {sname} bilinear 2d', texture, fmt, LINEAR, 2,
                 sign=sign)
    test('2_10_10_10_AS_16_16_16_16 bilinear 2d', '2_10_10_10', 54, LINEAR,
         2)
    test('16_16 YXYX bilinear 2d', '32', 25, LINEAR, 2,
         swizzle=swizzle('YXYX'))
