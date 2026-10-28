"""Bilinear DXT5A and DXN from vertex shaders at chosen 2D weights: where
the decoded palette values are filtered, and at what precision.

Each test is a 128x128 linear texture of 32x32 blocks (endian 8in16). Vertex
v fetches block v (column v % 32, row v // 32) between its inner texels (1,
1), (2, 1), (1, 2) and (2, 2), indices 5, 6, 9 and 10 of the block, at
unnormalized (4 bx + 3/2 + (wx + 1/2) / 64, 4 by + 3/2 + (wy + 1/2) / 64),
so the weights are wx and wy in 1/64. The swizzle reads red into XYZW (DXN:
XYXY, red and green).
- 'random odd': random endpoints and indices, wx and wy both odd.
- 'random': random endpoints, indices and weights.
- 'one tap': six-value blocks (a <= z) with index 6 (0) at three taps and
  index 0 (a) or 7 (255) at the fourth, the tap v % 4, both weights odd.
- 'two taps': index 6 at two taps, random entries at the other two.
- 'DXN random odd': as 'random odd', with an independent green block.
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
SIDE = 128
BLOCKS = SIDE // 4
VERTICES = BLOCKS * BLOCKS
LINEAR = (1, 1, 0)
TAPS = (5, 6, 9, 10)
f2w = gpugen.f2w


def odd(rng):
    return 2 * rng.randrange(32) + 1


def weights(name, rng):
    if 'odd' in name or 'tap' in name:
        return [(odd(rng), odd(rng)) for _ in range(VERTICES)]
    return [(rng.randrange(64), rng.randrange(64)) for _ in range(VERTICES)]


def alpha_block(a, z, taps, rng):
    """a | z << 8 and the 48-bit indices, `taps` at the inner texels and
    random indices elsewhere, as four 16-bit words."""
    indices = [rng.randrange(8) for _ in range(16)]
    for p, i in zip(TAPS, taps):
        indices[p] = i
    bits = sum(i << (3 * p) for p, i in enumerate(indices))
    return [a | z << 8, bits & 0xFFFF, (bits >> 16) & 0xFFFF, bits >> 32]


def random_block(rng):
    return alpha_block(rng.randrange(256), rng.randrange(256),
                       [rng.randrange(8) for _ in TAPS], rng)


def blocks(name, rng):
    out = []
    for v in range(VERTICES):
        if name.startswith('DXN'):
            out.append(random_block(rng) + random_block(rng))
        elif name.startswith('random'):
            out.append(random_block(rng))
        elif name == 'one tap':
            a = rng.randrange(256)
            z = rng.randrange(a, 256)
            taps = [6] * 4
            taps[v % 4] = rng.choice((0, 7))
            out.append(alpha_block(a, z, taps, rng))
        else:
            a = rng.randrange(256)
            z = rng.randrange(a, 256)
            taps = [rng.randrange(8) for _ in TAPS]
            for t in rng.sample(range(4), 2):
                taps[t] = 6
            out.append(alpha_block(a, z, taps, rng))
    return out


def texture(block_list):
    words = [w for b in block_list for w in b]
    data = struct.pack(f'>{len(words)}H', *words)
    return list(struct.unpack(f'>{len(data) // 4}I', data))


TESTS = ('random odd', 'random', 'one tap', 'two taps', 'DXN random odd')


def inputs():
    rng = random.Random(0xBC4)
    words = []
    for name in TESTS:
        for v, (wx, wy) in enumerate(weights(name, rng)):
            bx, by = v % BLOCKS, v // BLOCKS
            s = 4 * bx + 1.5 + (wx + 0.5) / 64
            t = 4 * by + 1.5 + (wy + 0.5) / 64
            words.append((s, t))
    return words


def build(suite):
    coords = inputs()
    # r1 = the coordinates of every test, (s, t) at x, y, z, w... per test.
    rows = []
    for v in range(VERTICES):
        row = []
        for i in range(len(TESTS)):
            row += coords[i * VERTICES + v]
        row += [0.0] * (-len(row) % 4)
        rows += [f2w(e) for e in row]
    suite.set_inputs(rows, 12)
    vertex = gpugen.fetch_inputs(12)
    rng = random.Random(0xB10C)
    for i, name in enumerate(TESTS):
        suite.add_texture(name, texture(blocks(name, rng)))
        dxn = name.startswith('DXN')
        swizzle = (0 | 1 << 3 | 0 << 6 | 1 << 9) if dxn else 0
        register, half = 1 + i // 2, 'zw' if i % 2 else 'xy'
        fetch = x.tfetch(5, register, half, SLOT,
                         denormalized=True).serialized()
        suite.test(name, gpugen.memexport_shader(
            12, [], [[gpugen.export_copy(5)]], fetches=vertex + [fetch]),
            fetch_constants={SLOT: (gpugen.texture_constant(
                49 if dxn else 59, SIDE, SIDE, pitch=SIDE, filters=LINEAR,
                endian=pm4.ENDIAN_8IN16, swizzle=swizzle), name)})
