"""
What the designer writes and what a universe takes to write, in bits.

The specification is the source code of a case study without comments and docstrings, compressed with lzma: an upper
bound on its description length, which depends on the language and on how the code is written. The physics is counted
on its own, because a designer who writes universes by hand needs it too. A universe is written as its non-empty
pixels and its laws; many universes can also be written together, as one compressed file.

  python paper/analysis/economy.py    # needs outs/plasticity/strict.npz and painter.npz (plasticity/record.py)
"""
import ast, lzma, math, os, pickle

import numpy as np

from paths import ROOT, DATA
from focused_figures import load
from backend.neural import perceptron as P

PIXELS, TOKENS, EMPTY = 24 * 24, 24, 1
LAW_BITS = math.log2(2 ** 4 * 3 ** 3)
UNIVERSES = 1000                            # the last successful trials of a run

ALL = None                                  # every function and class of the file
# the generator split in two (the rest of it turns the network's choices into a grid)
NETWORK = {'assembling': {'ppo': ['new_network', 'unpack', 'forward', 'decide', 'appraise']},
           'painting': {'painter_net': ['new_net', 'views', 'forward']}}
LEARNER = {'assembling': {'ppo': ALL, 'perceptron': ['Memory', 'PerceptronConfig', 'strict_config', 'Update', 'train']},
           'painting': {'painter_net': ALL, 'painter': ['PainterConfig', 'Update', 'new_buffer', 'train']}}
FIXED_PIXELS = {'assembling': 2, 'painting': 3}         # inputs, and for painting the output
SIDE_BITS = math.ceil(math.log2(24))
PHYSICS = {'perceptron': ['_is_particle', 'next_state', 'simulate']}
# part of the assembling generator: what the designer builds in about how a universe may be put together
GRAMMAR = {'perceptron': ['_centre_ok', '_landing', '_may_connect', '_cone_options', '_axon']}
SPEC = {
    'assembling': {
        'reward': {'perceptron': ['fire', 'answers', 'different']},     # and the last lines of play
        'generator': {
            'perceptron': ['head_sizes', '_centre_ok', '_landing', '_may_connect', '_cone_options', 'num_features', '_see',
                           '_axon', 'play', '_place_features', 'play_batch', 'Memory', 'blank', 'PerceptronConfig',
                           'strict_config', 'Update', 'train'],
            'ppo': ALL, 'engine': ['seed_cells', 'seed_rng']},
    },
    'painting': {
        'reward': {'painter': ['Rewards', 'Reading', 'new_reading', '_shape', '_label', '_distance', '_right', '_translate',
                               '_makes_xor', '_speak', '_function', '_kind', '_adds', '_complete', 'read']},
        'generator': {
            'painter': ['_span', '_towards', '_see', 'paint', 'paint_batch', 'PainterConfig', 'Update', 'new_buffer',
                        'play', 'untrained', 'train'],
            'painter_net': ALL, 'engine': ['seed_cells']},
    },
}


def definitions(module):
    """Name -> source of each function and class of a file of backend/neural/, without docstrings and comments."""
    with open(os.path.join(ROOT, 'backend', 'neural', module + '.py')) as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(inner) is not None:
                    inner.body = inner.body[1:] or [ast.Pass()]
            found[node.name] = ast.unparse(node)
    return found


def bits_of(parts):
    """Compressed size in bits of the named definitions."""
    text = []
    for module, names in parts.items():
        found = definitions(module)
        text += [found[n] for n in (found if names is ALL else names)]
    return packed_bits('\n'.join(text))


def packed_bits(text):
    return 8 * len(lzma.compress(text.encode(), format=lzma.FORMAT_RAW,
                                 filters=[dict(id=lzma.FILTER_LZMA2, preset=9 | lzma.PRESET_EXTREME)]))


def sparse_bits(grid):
    """A universe written on its own: how many pixels are not empty, which ones, what is on each, and the laws."""
    k = int((grid != EMPTY).sum())
    return math.log2(PIXELS + 1) + math.log2(math.comb(PIXELS, k)) + k * math.log2(TOKENS - 1) + LAW_BITS


def universes(name):
    """Bits for one universe on its own and for each of many written together, from the last successes of a run."""
    run = np.load(os.path.join(ROOT, 'outs', 'plasticity', name + '.npz'))
    right = run['grids'][run['correct'] == 4][-UNIVERSES:]
    assert len(right) == UNIVERSES
    packed = lzma.compress(right.tobytes(), preset=9 | lzma.PRESET_EXTREME)
    i, j = np.random.default_rng(0).integers(UNIVERSES, size=(2, 20000))
    differ = (right[i[i != j]] != right[j[i != j]]).sum(axis=(1, 2))       # pixels in which two of them differ
    return dict(alone=float(np.mean([sparse_bits(g) for g in right])), together=8 * len(packed) / UNIVERSES + LAW_BITS,
                distinct=len({g.tobytes() for g in right}), pixels=float(np.median((right != EMPTY).sum(axis=(1, 2)))),
                differ=float(np.median(differ)))


def parts(case, generator):
    """The generator in parts, each given the ones before it, and the few bits of grid, vocabulary and fixed pixels."""
    net = bits_of(NETWORK[case])
    both = bits_of(LEARNER[case])                       # the network's file is part of the learner's
    return dict(network=net, learning=both - net, building=generator - both,
                fixed=2 * SIDE_BITS + math.ceil(math.log2(TOKENS)) + FIXED_PIXELS[case] * 2 * SIDE_BITS)


def hints():
    """The two hints of the assembling reward (neurons that differ, neurons that are connected), given the end."""
    code, play = definitions('perceptron'), definitions('perceptron')['play']
    connected = play[play.rindex('for j in range(hidden + 1):'):play.index('correct = answers')]
    end = code['fire'] + '\n' + code['answers']
    return packed_bits(end + '\n' + code['different'] + '\n' + connected) - packed_bits(end)


def checking():
    """Running one learned universe in all four cases until nothing changes: steps and pixel updates (strict runs)."""
    steps, updates = [], []
    for run in load('perceptron')['runs']:
        if run['kind'] != 'strict' or not run['solved']:
            continue
        grid, laws = np.array(run['solution'][0]), run['solution'][1]
        ran = [P.simulate(grid, laws, 24, a, b, 480)[1] for a in (P.TRUE, P.FALSE) for b in (P.TRUE, P.FALSE)]
        steps.append(sum(ran))
        updates.append(sum(ran) * int((grid != P.EMPTY).sum()))
    return dict(steps=float(np.median(steps)), updates=float(np.median(updates)))


if __name__ == '__main__':
    out = dict(physics=bits_of(PHYSICS), dense=PIXELS * math.log2(TOKENS) + LAW_BITS)
    for case, run in (('assembling', 'strict'), ('painting', 'painter')):
        out[case] = dict({part: bits_of(files) for part, files in SPEC[case].items()}, **universes(run))
        out[case].update(parts(case, out[case]['generator']))
    out['assembling']['hints'] = hints()
    out['checking'] = checking()
    out['assembling']['grammar'] = bits_of(GRAMMAR)
    print(out)
    with lzma.open(os.path.join(DATA, 'economy.pkl.xz'), 'wb') as f:
        pickle.dump(out, f)
