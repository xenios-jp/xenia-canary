"""The minor axis of anisotropic filtering for gradients that aren't axis
aligned: texgrad's 'lvl' texture (z = 32 (k + f) between levels k and k + 1)
fetched trilinearly from vertex shaders with register gradients.

Vertex v (1024), its group of four sharing the first vertex's gradients:
r1 = (0.3, 0.6, 0, 0); r2 = (hx, hy, vx, vy) normalized (texels of 64),
each component a random float in texels with a random sign:
- 'random': magnitudes 2^U(-1, 2.5), so the major axis and the determinant
  |hx vy - hy vx| vary independently;
- 'near rotation': H = s (c, sn), V = s (-sn, c) for a random angle and
  s = 2^U(0, 2), each component then moved by a random few ulps, so the
  determinant sits close to s^2.
Each runs at aniso 2:1 and 4:1, and isotropically for the major axis.
"""

import math
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpugen  # noqa: E402
import xenos as x  # noqa: E402

SLOT = 1
VERTICES = 1024
SIDE = 64
LEVELS = (0, 6)
MIP_SPACING = 2048
TRILINEAR = (1, 1, 1)
f2w = gpugen.f2w


def nudge(f, rng):
    b = struct.unpack('<I', struct.pack('<f', f))[0] + rng.randint(-3, 3)
    return struct.unpack('<f', struct.pack('<I', b))[0]


def inputs():
    rng = random.Random(0xDE7)
    words = []
    for v in range(VERTICES):
        if v % 4 == 0:
            r = [rng.choice((-1, 1)) * 2 ** rng.uniform(-1, 2.5)
                 for _ in range(4)]
            a = rng.uniform(0, math.pi / 2)
            s = 2 ** rng.uniform(0, 2)
            c, sn = math.cos(a), math.sin(a)
            n = [nudge(e, rng) for e in (s * c, s * sn, -s * sn, s * c)]
        rows = [(0.3, 0.6, 0, 0), r, n]
        for i, row in enumerate(rows):
            words += [f2w(e if i == 0 else e / SIDE) for e in row]
    return words


def tag(level):
    t = 32 * level
    return t | (255 - t) << 8 | t << 16 | 0xFF << 24


def build(suite):
    suite.set_inputs(inputs(), 12)
    suite.add_texture('lvl base', [tag(0)] * (SIDE * SIDE))
    suite.add_texture('lvl mips', [tag(1 + d // MIP_SPACING)
                                   for d in range(6 * MIP_SPACING)])
    vertex = gpugen.fetch_inputs(12)
    move = gpugen.export_copy(7)

    def test(name, grad, aniso):
        words = gpugen.texture_constant(6, SIDE, SIDE, filters=TRILINEAR,
                                        pitch=SIDE, mips=LEVELS, aniso=aniso)
        sets = [x.set_texture_state(x.FETCH_SET_GRADIENTS_HORZ, grad,
                                    'xy').serialized(),
                x.set_texture_state(x.FETCH_SET_GRADIENTS_VERT, grad, 'zw')]
        fetches = vertex + sets + [x.tfetch(7, 1, 'xy', SLOT,
                                            use_reg_gradients=True)]
        suite.test(name, gpugen.memexport_shader(12, [], [[move]],
                                                 fetches=fetches),
                   fetch_constants={SLOT: (words, ('lvl base', 'lvl mips'))})

    for grad, label in ((2, 'random'), (3, 'near rotation')):
        for aniso, a in ((0, 'iso'), (2, 'aniso 2'), (3, 'aniso 3')):
            test(f'{label} {a}', grad, aniso)
