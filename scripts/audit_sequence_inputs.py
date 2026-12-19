"""Verify masked sequence inputs and diagnose fixed temporal sampling candidates."""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.landmark_sequences import LandmarkSequenceDataset, collate_sequences
from src.features.sequence_quality import validate_pool


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    config_path=ROOT/args.config
    config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    out=(ROOT/config['output_dir']).resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()):
        raise ValueError('Diagnostic outputs must stay under outputs')
    if (out/'summary.json').exists():
        raise FileExistsError('Choose a fresh audit output directory')
    before=json.loads((out/'source_before.json').read_text(encoding='utf-8'))
    expected=json.loads((ROOT/config['quality_summary']).read_text(encoding='utf-8'))
    load_started=time.perf_counter()
    full=LandmarkSequenceDataset.from_directory(ROOT/config['feature_dir'],expected_hashes=expected['input_artifact_sha256'])
    load_seconds=time.perf_counter()-load_started
    validate_pool(full.records,config)
    manifest_path=ROOT/config['frame_manifest']
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    sources={r['member']:r for r in manifest}
    if len(sources)!=len(manifest) or set(sources)!={r['member'] for r in full.records}:
        raise ValueError('Feature records and source manifest differ')
    for record in full.records:
        source=sources[record['member']]
        if any(record[k]!=source[k] for k in ('sha256','path','frame_index','sequence_frames')):
            raise ValueError('Feature provenance differs from source manifest')
    ref_path=ROOT/config['reference_annotations']
    annotations=yaml.safe_load(ref_path.read_text(encoding='utf-8'))
    references=annotations['references']
    for ref in references:
        rows=full.groups[ref['sequence']]
        for start,stop in ref['windows']:
            if not 0<=start<=stop<len(rows):
                raise ValueError('Reference phase is outside the source sequence')
    summaries, per_sequence, phase_rows, plans=[],[],[],[]
    all_samples={}
    for target in config['sampling_candidates']:
        mode='full' if target is None else f'uniform_{target}'
        dataset=LandmarkSequenceDataset(full.records,full.hand_xyz,full.hand_mask,full.pose_xyz,
                                        full.pose_mask,full.side_to_detection,target)
        started=time.perf_counter()
        samples=[dataset[i] for i in range(len(dataset))]
        for start in range(0,len(samples),config['batch_size']):
            batch=collate_sequences(samples[start:start+config['batch_size']])
            for prefix in ('hand','pose'):
                values,mask=batch[f'{prefix}_xyz'],batch[f'{prefix}_mask']
                if not np.isfinite(values).all() or (values[~mask]!=0).any():
                    raise ValueError('Nonfinite or nonzero masked input')
                if mask[~batch['time_mask']].any():
                    raise ValueError('Time padding contains valid points')
            if (batch['source_indices'][~batch['time_mask']]!=-1).any():
                raise ValueError('Time padding has a source frame')
        elapsed=time.perf_counter()-started
        selected_total=zero_hands=padding=lost_hands=0
        for sample in samples:
            real=sample['time_mask']
            ids=sample['source_indices'][real]
            rows=sample['source_rows'][real]
            if len(set(ids))!=len(ids) or not (np.diff(ids)>0).all():
                raise ValueError('Repeated or reordered source frames')
            for prefix,xyz,mask in (('hand',full.hand_xyz,full.hand_mask),('pose',full.pose_xyz,full.pose_mask)):
                if not np.array_equal(sample[f'{prefix}_mask'][real],mask[rows]):
                    raise ValueError('Source point mask changed')
                if not np.array_equal(sample[f'{prefix}_xyz'][real],np.where(mask[rows,...,None],xyz[rows],0)):
                    raise ValueError('Valid source coordinates changed')
            sequence=sample['sample_id'];original_rows=full.groups[sequence]
            for frame_id,row in zip(ids,rows):
                if full.records[row]['frame_index']!=frame_id or full.records[row]['sequence']!=sequence:
                    raise ValueError('Source index mapping is invalid')
            any_hand=sample['hand_valid'][real].any(axis=1)
            lost=bool(full.hand_mask[original_rows].any() and not any_hand.any())
            selected_total+=len(ids);zero_hands+=int((~any_hand).sum())
            padding+=int((~real).sum());lost_hands+=lost
            per_sequence.append(dict(mode=mode,sequence=sequence,class_id=sample['class_id'],
                                     signer_id=sample['signer_id'],source_frames=sample['original_length'],
                                     selected_frames=len(ids),padding_slots=int((~real).sum()),
                                     selected_zero_hand_frames=int((~any_hand).sum()),
                                     lost_all_hand_outputs=lost,
                                     maximum_source_frame_gap=int(np.diff(ids).max()) if len(ids)>1 else 0))
            plans.append(dict(mode=mode,sequence=sequence,source_indices=sample['source_indices'].tolist(),
                              source_rows=sample['source_rows'].tolist()))
        lookup={s['sample_id']:s for s in samples}
        current_phases=[]
        for ref in references:
            sample=lookup[ref['sequence']]
            valid=sample['time_mask'];ids=sample['source_indices'][valid]
            hand_present=sample['hand_valid'][valid].any(axis=1)
            for phase,(lower,upper) in enumerate(ref['windows'],1):
                selected=(ids>=lower)&(ids<=upper)
                row=dict(mode=mode,sequence=ref['sequence'],label=ref['label'],phase=phase,
                         first_source_index=lower,last_source_index=upper,
                         selected_phase=bool(selected.any()),
                         selected_phase_with_hand_output=bool((selected&hand_present).any()),
                         selected_source_indices=json.dumps(ids[selected].tolist()))
                phase_rows.append(row);current_phases.append(row)
        summaries.append(dict(mode=mode,sequences=len(samples),source_frames=len(full.records),
                              selected_distinct_frames=selected_total,padding_slots=padding,
                              selected_zero_hand_frames=zero_hands,
                              selected_zero_hand_fraction=zero_hands/selected_total,
                              sequences_losing_all_hand_outputs=lost_hands,
                              reference_phases=len(current_phases),
                              reference_phases_selected=sum(r['selected_phase'] for r in current_phases),
                              reference_phases_with_hand_output=sum(r['selected_phase_with_hand_output'] for r in current_phases),
                              fetch_and_collate_seconds=elapsed))
        all_samples[mode]=lookup
    pages=[]
    for number,ref in enumerate(references,1):
        source_rows=full.groups[ref['sequence']]
        phase_ids={i for a,b in ref['windows'] for i in range(a,b+1)}
        images={}
        for i,row in enumerate(source_rows):
            record=full.records[row];path=ROOT/record['path']
            if sha(path)!=record['sha256']:raise ValueError('Review source image changed')
            with Image.open(path) as image:images[i]=image.convert('RGB').resize((128,128))
        height=sum(32+((int(v[ref['sequence']]['time_mask'].sum())+9)//10)*150 for v in all_samples.values())
        sheet=Image.new('RGB',(1280,height),'white');y=0
        for mode,lookup in all_samples.items():
            sample=lookup[ref['sequence']];ids=sample['source_indices'][sample['time_mask']]
            ImageDraw.Draw(sheet).text((4,y+4),f"{mode}: {ref['sequence']} | real={len(ids)} pad={int((~sample['time_mask']).sum())} | border=reviewed phase",fill='black')
            y+=32
            for j,i in enumerate(ids):
                x=(j%10)*128;yy=y+(j//10)*150
                sheet.paste(images[int(i)],(x,yy+20))
                draw=ImageDraw.Draw(sheet);draw.text((x+3,yy+3),f'frame {i+1}',fill='black')
                if int(i) in phase_ids:draw.rectangle((x,yy+20,x+127,yy+147),outline='red',width=3)
            y+=((len(ids)+9)//10)*150
        name=f'sampling_reference_{number:02d}.jpg';sheet.save(out/name,quality=95)
        pages.append(dict(file=name,sequence=ref['sequence'],label=ref['label']))
    if not all((ROOT/p).is_file() and sha(ROOT/p)==h for p,h in before.items()):
        raise ValueError('Protected sources changed during the input audit')
    raw_before={Path(p).as_posix() for p in before if Path(p).as_posix().startswith('data/raw/')}
    raw_after={p.relative_to(ROOT).as_posix() for p in (ROOT/'data/raw/nationalcsl_dp_v3').rglob('*') if p.is_file()}
    if raw_before!=raw_after:raise ValueError('Raw source file set changed')
    summary=dict(scope=config['scope'],sequences=len(full),classes=len(full.class_to_index),
                 frames=len(full.records),load_and_validate_seconds=load_seconds,candidates=summaries,
                 all_input_masks_numeric_values_batches_and_provenance_verified=True,
                 protected_sources_unchanged=True,protected_files=len(before),raw_file_set_unchanged=True,
                 reference_author=annotations['author'],reference_scope=annotations['scope'],
                 reference_cases=len(references),reference_index_convention=annotations['index_convention'],
                 review_pages=pages,formal_training_sampling='not_selected',formal_split_created=False,
                 recognition_training_run=False,
                 source_sha256={config['frame_manifest']:sha(manifest_path),config['quality_summary']:sha(ROOT/config['quality_summary'])},
                 config_sha256=sha(config_path),reference_sha256=sha(ref_path),
                 code_sha256={p:sha(ROOT/p) for p in ['src/datasets/landmark_sequences.py','scripts/audit_sequence_inputs.py','tests/test_landmark_sequences.py']})
    write_csv(out/'candidate_summary.csv',summaries)
    write_csv(out/'per_sequence.csv',per_sequence)
    write_csv(out/'reference_phases.csv',phase_rows)
    write_json(out/'sampling_plans.json',plans)
    write_json(out/'class_to_index.json',full.class_to_index)
    write_json(out/'summary.json',summary)
    body=['<!doctype html><meta charset="utf-8"><title>序列加载与时间采样检查</title>',
          '<style>body{max-width:1300px;margin:30px auto;font:16px sans-serif}img{max-width:100%}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}</style>',
          '<h1>序列加载与时间采样检查</h1><p>8 条开发序列中的助手观察片段，仅作诊断参照。红框为采到的观察片段；帧号从 1 开始。未标注帧不等于无动作，没有动作分割真值或识别成绩。</p>',
          '<p>短序列保留原帧后补空位，不重复帧；补位未画在下图中。原始缺失与时间补位用不同 mask 表示。</p>',
          '<p><a href="candidate_summary.csv">候选设置统计</a> · <a href="reference_phases.csv">逐片段检查</a> · <a href="sampling_plans.json">完整采样索引</a></p>',
          '<table><tr><th>设置</th><th>保留源帧</th><th>时间补位</th><th>观察片段命中</th><th>片段有手部输出</th></tr>']
    for s in summaries:
        body.append(f"<tr><td>{s['mode']}</td><td>{s['selected_distinct_frames']}</td><td>{s['padding_slots']}</td><td>{s['reference_phases_selected']}/{s['reference_phases']}</td><td>{s['reference_phases_with_hand_output']}/{s['reference_phases']}</td></tr>")
    body.append('</table>')
    for page in pages:body.append(f"<h2>{html.escape(page['sequence'])} {html.escape(page['label'])}</h2><img src=\"{page['file']}\">")
    with (out/'review.html').open('x',encoding='utf-8') as stream:stream.write('\n'.join(body))
    print(json.dumps(dict(sequences=len(full),frames=len(full.records),candidates=summaries),ensure_ascii=True))


if __name__=='__main__':main()
