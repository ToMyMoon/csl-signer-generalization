"""Check existing assignments against explicit chat identities, not point quality."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / 'data/processed'
    packet = json.loads((ROOT / 'outputs/manual_review_20260927/selection.json').read_text(encoding='utf-8'))
    records = json.loads((base / 'sequence_audit_20260927/records.json').read_text(encoding='utf-8'))
    assignments = json.loads((base / 'sequence_audit_20260927/assignment_records.json').read_text(encoding='utf-8'))
    folder = base / 'chat_manual_review'
    files = sorted(folder.glob('case_*landmark_feedback*.json')) + sorted(folder.glob('cases_*feedback*.json'))
    results = []
    seen = set()
    for path in files:
        loaded = json.loads(path.read_text(encoding='utf-8'))
        for item in loaded if isinstance(loaded, list) else [loaded]:
            row = item['row']
            if item['source_sha256'] != records[row]['sha256'] or item['packet_id'] != packet['packet_id']:
                raise ValueError('Feedback source mismatch')
            identities = {0: item.get('yellow_hand'), 1: item.get('purple_hand')}
            exact = {'person_left_hand': 'left', 'person_right_hand': 'right'}
            if item.get('detected_hand_correspondence') in exact:
                identities[0] = exact[item['detected_hand_correspondence']]
            for slot, identity in identities.items():
                # "Mainly left" may indicate mixed-hand landmarks. Do not
                # convert it into an unambiguous whole-detection identity.
                if identity not in ('left', 'right'):
                    continue
                if slot >= records[row]['hands_detected'] or (row, slot) in seen:
                    raise ValueError('Invalid or duplicate reviewed detection')
                seen.add((row, slot))
                ids = assignments[row]['side_to_detection']
                predicted = ('left', 'right')[ids.index(slot)] if slot in ids else None
                results.append(dict(case=item['case_number'], row=row, detection=slot,
                                    user_identity=identity, assigned_identity=predicted,
                                    result='abstained' if predicted is None else 'agrees' if predicted == identity else 'disagrees',
                                    feedback_file=path.name))
    report = dict(scope='Explicit user identities on selected development detections only; not landmark accuracy or population performance',
                  counts=dict(Counter(r['result'] for r in results)), detections=results,
                  note='Mainly-left, unknown and nonexistent slots excluded; tentative geometry judgments do not prove point quality.')
    target = base / 'manual_identity_audit_20260929.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(report['counts'])


if __name__ == '__main__':
    main()
