"""Compare all CPU oracle dumps to an NEMO_TRACE directory (numpy)."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np


def compare(reference, candidate):
    paths = sorted(reference.glob('p*_*.f32'))
    if not paths or {p.name for p in paths} != {p.name for p in candidate.glob('p*_*.f32')}:
        raise ValueError('missing or extra trace files')
    metrics = defaultdict(list)
    for path in paths:
        tag = path.stem.split('_', 1)[1]
        ref, test = (np.fromfile(p, dtype='<f4').astype(np.float64) for p in (path, candidate/path.name))
        if not ref.size or test.shape != ref.shape or not np.isfinite([ref, test]).all():
            raise ValueError(f'bad trace: {path.name}')
        rel = np.sqrt(np.sum((ref-test)**2) / max(np.sum(ref**2), 1e-30))
        metrics[tag].append((rel, np.max(np.abs(ref-test))))
        if tag in ('logits', 'mtp'):
            a = ref - np.max(ref)
            b = test - np.max(test)
            p = np.exp(a) / np.sum(np.exp(a))
            kl = np.sum(p * (a-b)) + np.log(np.sum(np.exp(b))/np.sum(np.exp(a)))
            print(f'{path.stem}: top1={ref.argmax()}/{test.argmax()} rel_l2={rel:.7g} KL={kl:.7g}')
    print('tag count median_rel_l2 max_rel_l2 max_absolute')
    for tag, rows in metrics.items():
        err, peak = np.array(rows).T
        print(f'{tag} {len(rows)} {np.median(err):.6g} {max(err):.6g} {max(peak):.6g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    compare(args.reference, args.candidate)
