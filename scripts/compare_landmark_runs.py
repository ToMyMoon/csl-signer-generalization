"""Compare a single-factor hand extraction ablation; coverage is not accuracy."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--factor', choices=('hand_detection_confidence', 'hand_crop'), default='hand_detection_confidence')
    args = parser.parse_args()
    paths = [ROOT / args.reference, ROOT / args.candidate]
    records = [json.loads((p / 'records.json').read_text(encoding='utf-8')) for p in paths]
    summaries = [json.loads((p / 'summary.json').read_text(encoding='utf-8')) for p in paths]
    arrays = [np.load(p / 'landmarks.npz') for p in paths]
    if len(records[0]) != len(records[1]):
        raise ValueError('Different sample counts')
    for a, b in zip(*records):
        for key in ('row', 'path', 'sha256', 'sequence', 'frame_index'):
            if a[key] != b[key]:
                raise ValueError(f'Source mismatch: {key}')
    for key in ('models', 'packages', 'manifest_sha256'):
        if summaries[0][key] != summaries[1][key]:
            raise ValueError(f'Uncontrolled difference: {key}')
    ignored = {'run_id', 'output_dir', 'figure_dir', args.factor}
    configs = [{k: v for k, v in s['config'].items() if k not in ignored} for s in summaries]
    if configs[0] != configs[1]:
        raise ValueError('More than the selected experimental factor changed')
    for key in arrays[0].files:
        a, b = arrays[0][key], arrays[1][key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'Shape/dtype mismatch: {key}')
        if key.startswith('pose_') and not np.array_equal(a, b, equal_nan=True):
            raise ValueError('Pose changed despite fixed pose settings')
    for data in arrays:
        for prefix in ('hand', 'pose'):
            xyz, usable = data[f'{prefix}_xyz'], data[f'{prefix}_usable']
            if not np.isnan(xyz[~data[f'{prefix}_detected']]).all():
                raise ValueError('Missing detections must be NaN')
            if not np.isfinite(xyz[usable]).all():
                raise ValueError('Nonfinite usable coordinates')
            if not ((xyz[..., :2][usable] >= 0) & (xyz[..., :2][usable] <= 1)).all():
                raise ValueError('Usable coordinates outside image')
    changes, transitions = [], Counter()
    for i, (a, b) in enumerate(zip(*records)):
        na, nb = a['hands_detected'], b['hands_detected']
        transitions[f'{na}->{nb}'] += 1
        # Detection slot order can change. Compare the best permutation when
        # cardinality is equal; do not transfer manual anatomical labels.
        delta = None
        if na == nb:
            x, y = arrays[0]['hand_xyz'][i, :na], arrays[1]['hand_xyz'][i, :nb]
            delta = min(float(np.max(np.abs(x - y[list(p)]))) for p in permutations(range(nb))) if nb else 0.0
        if na != nb or delta > 1e-6:
            changes.append(dict(row=i, member=a['member'], before=na, after=nb,
                                best_permutation_max_xyz_difference=delta))
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    report = dict(scope='Development coverage and coordinate changes, NOT accuracy',
                  reference=args.reference, candidate=args.candidate, factor=args.factor,
                  verified=['same sources, models, packages and manifests',
                            'only selected factor changed in configuration', 'pose arrays identical',
                            'shapes, dtypes, missing masks and usable coordinate bounds'],
                  frames=len(records[0]), transitions=dict(transitions), changed_frames=changes,
                  reference_overall=summaries[0]['overall'], candidate_overall=summaries[1]['overall'])
    (output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for page in range((len(changes) + 4) // 5):
        sheet = Image.new('RGB', (768, 286 * len(changes[page*5:page*5+5])), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, change in enumerate(changes[page*5:page*5+5]):
            i = change['row']
            sources = [ROOT / records[0][i]['path']] + [ROOT / s['config']['figure_dir'] / f'{i:03d}.png' for s in summaries]
            draw.text((4, j*286+5), f"row {i}: original | reference | candidate ({change['before']} -> {change['after']})", fill='black')
            for col, source in enumerate(sources):
                with Image.open(source) as im:
                    sheet.paste(im.convert('RGB'), (col*256, j*286+30))
        sheet.save(output / f'changes_{page+1}.jpg', quality=95)
    print(json.dumps({k: v for k, v in report.items() if k != 'changed_frames'}, indent=2))


if __name__ == '__main__':
    main()
