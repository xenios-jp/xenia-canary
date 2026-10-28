"""The 32_FLOAT blender's alpha and colour factors, which `blend` left
unexplained (its wide values saturate). The target blends the word's two
16-bit halves as int16 lanes; these values keep the products in range.

Textures (64x32 float4, texel i = x + 64y): the red word's low half a random
int16 in [-1536, 1536), its high half a normal float's in 0x0080..0x05FF, or
in 0x8080..0x85FF for every fourth texel (a negative float). Texel 0 is 0.
Alpha is ALPHAS[i % len(ALPHAS)] for i < 256, then uniform in [-2, 4); the
console ignores it (the alpha factors read the high half).

Tests: each factor of FACTORS as the source factor (destination ZERO) and,
SRC_ALPHA_SATURATE aside, as the destination factor (source ZERO), all ADD,
alpha ONE ADD ZERO. Resolved as `blend` resolves 32_FLOAT.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpugen  # noqa: E402
import rb  # noqa: E402

ZERO, ONE, ADD = 0, 1, 0
NO_BLEND = 0x00010001
FACTORS = [('SRC_COLOR', 4), ('INV_SRC_COLOR', 5), ('SRC_ALPHA', 6),
           ('INV_SRC_ALPHA', 7), ('DST_COLOR', 8), ('INV_DST_COLOR', 9),
           ('DST_ALPHA', 10), ('INV_DST_ALPHA', 11),
           ('SRC_ALPHA_SATURATE', 16)]
ALPHAS = [0.0, 1.0, 0.5, 0.25, 0.75, 2.0, 31.5, 32.0, 100.0, -1.0, -0.5,
          1 / 3, 1 / 1024, 0.5 / 1024, 1023 / 1024, 1.5]
f2w = gpugen.f2w


def texture(rng):
    words = []
    for i in range(rb.WIDTH * rb.HEIGHT):
        lo = rng.randrange(-1536, 1536) & 0xFFFF
        hi = rng.randrange(0x0080, 0x0600) | (0x8000 if i % 4 == 3 else 0)
        red = 0 if i == 0 else hi << 16 | lo
        alpha = (ALPHAS[i % len(ALPHAS)] if i < 256 else rng.uniform(-2, 4))
        words += [red, 0, 0, f2w(alpha)]
    return words


def build(suite):
    rng = random.Random(0x32F)
    suite.set_inputs(rb.RECT, 2)
    suite.add_texture('src', texture(rng))
    suite.add_texture('dst', texture(rng))
    _, rt_format, _, dest_format, number = {f[0]: f for f in rb.FORMATS}[
        '32_FLOAT']
    state = rb.registers(rt_format) + [
        ('RB_BLEND_RED', [f2w(v) for v in (0.3, 0.6, 0.9, 0.1)])]
    resolve = gpugen.resolve_registers(
        rb.WIDTH, rb.HEIGHT, dest_format, rb.TEXEL_BYTES[dest_format], number)
    tests = [(f'source {n}', code | ADD << 5 | ZERO << 8)
             for n, code in FACTORS]
    tests += [(f'dest {n}', ZERO | ADD << 5 | code << 8)
              for n, code in FACTORS if code != 16]
    for name, control in tests:
        rb.test(suite, name, 'src', state, resolve,
                passes=[([('RB_BLENDCONTROL0', [NO_BLEND])], rb.fetch('dst'))],
                after_passes=[('RB_BLENDCONTROL0', [control | ONE << 16])])
