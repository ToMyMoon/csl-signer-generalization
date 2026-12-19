"""Freeze P01 roles and vocabulary from existing directory metadata, offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.protocol import signer_partition,digest,load_protocol
from scripts.inspect_public_data import new_file
from scripts.plan_development_batch import select_classes,csv_data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    source=yaml.safe_load((ROOT/'configs/next_development_batch.yaml').read_text(encoding='utf-8'))
    catalog_path=ROOT/source['catalog_dir']/'catalog.json'
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    people=sorted(s['signer_id'] for s in catalog['signers'])
    partition=signer_partition(people)
    root='data/splits/protocol_v1'
    config=dict(protocol_id='protocol_v1',**partition,view='front',
                role_rule='sha256(UTF8("signer_split_20261130:" + participant_id)), ascending hex',
                cv_rule='sha256(UTF8("signer_cv_20261130:" + participant_id)), ascending hex, consecutive pairs',
                training_seeds=[0,1,2],tuning_seed=0,data_selection_seed=20261130,
                test_policy=dict(no_images_or_visualizations=True,quality_aggregate_only=True,
                                 no_evaluation_in=['M2','M3','M4','M5'],final_evaluation='M6 once after configurations freeze',
                                 changes_after_test_must_be_logged_and_labelled=True),
                identity_policy=dict(id_source='Participant archive numbering',real_identity_independently_verified=False,
                                     previously_viewed_signers=['Participant_01','Participant_02','Participant_03']),
                vocabulary_rule='V1 existing 47; V2 plus first 153 sha256_rank_v1 with seed 20261130; no skipping',
                vocabularies={v:dict(classes=n,path=f'{root}/{v}/vocabulary.csv',
                                      splits={r:f'{root}/{v}/{r}.csv' for r in ('train','val','test')},
                                      cv_groups=f'{root}/{v}/cv_groups.csv') for v,n in [('V1',47),('V2',200)]},
                feature_dir='data/processed/protocol_v1_features_20261130',
                frame_dir='data/processed/protocol_v1_frames_20261130',
                frame_manifest='data/processed/protocol_v1_frames_20261130/frames.json',
                plan_dir='data/processed/protocol_v1_plan_20261130',
                report_dir='outputs/protocol_v1_20261130',
                source_metadata=source['metadata'],labels=source['labels'],archives=source['archives'],
                historical_frame_manifest='data/processed/development_pool_v2_20261111/frames.json',
                historical_features='data/processed/development_landmarks_20261111',
                limits=dict(new_frames=60000,new_image_bytes=1_000_000_000,
                            maximum_requested_bytes_per_archive=95_000_000,
                            aggregate_maximum_requested_bytes=950_000_000),
                recognition_training_allowed_in_P01=False)
    config_path=ROOT/'configs/protocol_v1.yaml'
    encoded=yaml.safe_dump(config,allow_unicode=True,sort_keys=False).encode('utf-8')
    if args.check:
        if config_path.read_bytes()!=encoded:raise ValueError('Protocol configuration changed')
        load_protocol(config_path)
    else:new_file(config_path,encoded)
    # No image access occurs above: roles are persisted before any new download.
    with (ROOT/source['labels']).open(encoding='utf-8-sig',newline='') as stream:
        labels={r[0]:r[1] for r in list(csv.reader(stream))[1:]}
    prior=json.loads((ROOT/config['historical_frame_manifest']).read_text(encoding='utf-8'))
    v1=sorted({r['sequence'].replace('\\','/').split('/')[-1] for r in prior})
    if len(v1)!=47:raise ValueError('V1 must contain exactly the existing 47 classes')
    inventories={}
    counts={};common=None
    for person in people:
        path=ROOT/source['archives'][person]['inventory']
        if digest(path)!=catalog['inventory_sha256'][source['archives'][person]['inventory']]:
            raise ValueError('Previously audited inventory changed')
    with (ROOT/source['catalog_dir']/'sequence_inventory.csv').open(encoding='utf-8-sig',newline='') as stream:
        available={p:set() for p in people}
        for r in csv.DictReader(stream):
            if r['view']=='front' and r['frame_indices_complete']=='True':
                counts[(r['signer_id'],r['class_id'])]=int(r['frames']);available[r['signer_id']].add(r['class_id'])
        common=set.intersection(*available.values())
    selected,_,_,ranked=select_classes(common,v1,counts,people,20261130,153,10**12)
    v2=sorted(set(v1)|set(selected))
    if len(selected)!=153 or len(v2)!=200 or not set(v2)<=common:
        raise ValueError('STOP: a selected class lacks complete front sequences')
    new_frames=sum(counts[(p,c)] for p in people for c in v2 if not(p in people[:3] and c in v1))
    if new_frames>60000:raise ValueError(f'STOP: new frames {new_frames} exceed 60000')
    total_bytes=compressed_bytes=0;download_files=[];full_frames=sum(counts[(p,c)] for p in people for c in v2)
    for person in people:
        archive=source['archives'][person];file_id=archive['file_id']
        ids=selected if person in people[:3] else v2
        by_sequence={c:[] for c in ids};archive_bytes=0;compressed=0
        with (ROOT/archive['inventory']).open(encoding='utf-8',newline='') as stream:
            for r in csv.DictReader(stream):
                parts=r['member'].replace('\\','/').split('/')
                if len(parts)==4 and parts[0]==person and parts[1]=='front' and parts[2] in by_sequence and parts[3]:
                    by_sequence[parts[2]].append(int(Path(parts[3]).stem))
                    archive_bytes+=int(r['size']);compressed+=int(r['compressed_size'])
        for c,indices in by_sequence.items():
            if sorted(indices)!=list(range(1,counts[(person,c)]+1)):
                raise ValueError('STOP: missing or noncontinuous selected source sequence')
        total_bytes+=archive_bytes;compressed_bytes+=compressed
        plan=dict(schema_version=1,scope='Protocol v1 automatic front-only import; test protected',
                  protocol_path='configs/protocol_v1.yaml',protocol_sha256=digest(config_path),
                  download_file_ids=[file_id],selected_class_ids=list(ids),
                  metadata_sha256=digest(ROOT/source['metadata']),
                  inventory_sha256_by_file_id={str(file_id):digest(ROOT/archive['inventory'])},
                  remote_max_bytes=config['limits']['maximum_requested_bytes_per_archive'],
                  validate_rgb=True,write_transfer_stats=True,
                  expected_frames=sum(counts[(person,c)] for c in ids),expected_image_bytes=archive_bytes)
        path=f"{config['plan_dir']}/{file_id}_selection.json"
        new_file(ROOT/path,json.dumps(plan,ensure_ascii=False,indent=2).encode('utf-8'))
        download_files.append(dict(participant=person,file_id=file_id,selection_file=path,
                                   expected_frames=plan['expected_frames'],expected_image_bytes=archive_bytes))
    if total_bytes>1_000_000_000:raise ValueError('STOP: expected image download exceeds 1 GB')
    for version,ids in [('V1',v1),('V2',v2)]:
        rows=[dict(class_id=c,gloss=labels[c],**{p+'_frames':counts[(p,c)] for p in people}) for c in ids]
        new_file(ROOT/config['vocabularies'][version]['path'],csv_data(list(rows[0]),rows))
    summary=dict(protocol_sha256=digest(config_path),v1_class_ids=v1,new_class_ids=selected,v2_class_ids=v2,
                 ranked_candidate_sha256=hashlib.sha256('\n'.join(ranked).encode()).hexdigest(),
                 new_sequences=2000-141,new_frames=new_frames,new_image_bytes=total_bytes,
                 new_compressed_image_bytes=compressed_bytes,total_frames=full_frames,
                 maximum_wire_requested_bytes=950_000_000,
                 expected_range_traffic_note='Per-archive hard budgets sum to 950 MB, including failed request reservations',
                 downloads=download_files)
    new_file(ROOT/config['plan_dir']/'download_plan.json',json.dumps(summary,ensure_ascii=False,indent=2).encode('utf-8'))
    print(json.dumps(dict(roles=config['roles'],cv=config['cv_folds'],new_sequences=1859,
                          new_frames=new_frames,new_image_bytes=total_bytes,total_frames=full_frames)))


if __name__=='__main__':main()
