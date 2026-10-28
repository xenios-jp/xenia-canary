"""texdecode's linear 8_8_8_8 cases (unsigned, signed, gamma, at its ten
texel offsets) with the pixel shader's interpolated texture coordinates
exported beside the fetch: each pixel exports two elements, the fetched
float4 and r0 (u, v, 0, 1) as the texture unit received it. Draws, textures
and fetch constants are texdecode's; see there. Separates interpolation from
the texture unit's coordinate and filter precision.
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
    'texdecode_suite', os.path.join(HERE, 'texdecode.py'))
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)

CASES_PER_TEST = 16
ELEMENTS = 2


def cases():
    return [c for c in td.cases()
            if c['filter'] == td.LINEAR and c['format'] == 6]


def tests():
    count = len(cases())
    return [(f'cases {i}-{min(i + CASES_PER_TEST, count) - 1}',
             list(range(i, min(i + CASES_PER_TEST, count))))
            for i in range(0, count, CASES_PER_TEST)]


def pixel_shader():
    fetch = x.tfetch(2, 0, 'xyz', td.SLOT, dimension=1, aniso_filter=0x3F,
                     fetch_valid_only=False, sample_location=1)
    K = td.K
    index = [x.alu(vector_op=x.V_FLOOR, vector_dest=3, vector_mask=0x3,
                   src1=x.r(td.PARAM_GEN, absolute=True),
                   src2=x.r(td.PARAM_GEN, absolute=True)),
             x.alu(vector_op=x.V_MAD, vector_dest=3, vector_mask=0x1,
                   src1=x.r(3, 'y'), src2=x.c(K, 'y'), src3=x.r(3, 'x')),
             x.alu(vector_op=x.V_ADD, vector_dest=3, vector_mask=0x1,
                   src1=x.r(3, 'x'), src2=x.c(K, 'x'))]
    return gpugen.memexport_pixel_shader(
        index, [[gpugen.export_copy(2)], [gpugen.export_copy(0)]],
        x.r(3, 'x'), fetches=[fetch])


def build(suite):
    all_cases = cases()
    inputs, draws = [], {}
    for c in all_cases:
        offset = tuple(c['offset'])
        if offset not in draws:
            draws[offset] = (pm4.PRIM_TRIANGLE_LIST, len(inputs) // 8, 6)
            inputs += td.quad(*offset)
    suite.set_inputs(inputs, 8)
    suite.export_slots = CASES_PER_TEST * td.SIDE * td.SIDE
    textures = {}
    for c in all_cases:
        if c['data'] not in textures:
            textures[c['data']] = c['name']
            suite.add_texture(c['name'], td.memory(c))
    shader = gpugen.interpolating_vertex_shader(8)
    pixel = pixel_shader()
    f2w = gpugen.f2w
    for name, indices in tests():
        passes = []
        for k, i in enumerate(indices):
            c = all_cases[i]
            passes.append((
                [('SHADER_CONSTANT_264_X',
                  [f2w(float(k * td.SIDE * td.SIDE)), f2w(float(td.SIDE)),
                   0, 0])],
                {td.SLOT: (td.fetch_constant(c), textures[c['data']])},
                draws[tuple(c['offset'])]))
        last, fetch, draw = passes.pop()
        suite.test(name, shader, constants={256 + td.K: last[0][1]},
                   elements=ELEMENTS, pixel_shader=pixel,
                   program_cntl=td.PROGRAM_CNTL, registers=td.REGISTERS,
                   passes=passes, after_passes=last, fetch_constants=fetch,
                   draw=draw)
