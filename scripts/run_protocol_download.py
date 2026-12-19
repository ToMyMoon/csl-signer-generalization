"""Run bounded range imports, cancelling all active imports on the first failure."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import re
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.protocol import load_protocol,digest
from scripts.inspect_public_data import new_file


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--run-id', help='Place this frozen-plan run in separate log and import directories')
    parser.add_argument('--max-range-bytes', type=int)
    parser.add_argument('--prior-budget', type=Path, help='Prior requested bytes per file ID, including diagnostic requests')
    args=parser.parse_args()
    prior_budget=json.loads(args.prior_budget.read_text(encoding='utf-8')) if args.prior_budget else {}
    if args.run_id and not re.fullmatch(r'[A-Za-z0-9_]+',args.run_id):
        parser.error('run-id must contain only letters, numbers and underscores')
    protocol_path=ROOT/'configs/protocol_v1.yaml'
    p=yaml.safe_load(protocol_path.read_text(encoding='utf-8')) if args.run_id else load_protocol(protocol_path)
    plan=json.loads((ROOT/p['plan_dir']/'download_plan.json').read_text(encoding='utf-8'))
    if digest(protocol_path)!=plan['protocol_sha256']:raise ValueError('Protocol changed after planning')
    if not 1<=args.workers<=3:raise ValueError('Use one to three bounded import processes')
    report=ROOT/p['report_dir'];imports=Path(p['frame_dir'])/'imports'
    if args.run_id:
        report=report.with_name(report.name+'_'+args.run_id)
        imports=imports.with_name('imports_'+args.run_id)
        if (ROOT/imports).exists() or report.exists():
            parser.error('Run already exists; select a fresh run ID')
        metadata_sha=digest(ROOT/p['source_metadata'])
        for item in plan['downloads']:
            selection=json.loads((ROOT/item['selection_file']).read_text(encoding='utf-8'))
            if selection['metadata_sha256']!=metadata_sha or selection['protocol_sha256']!=plan['protocol_sha256']:
                raise ValueError('Pinned metadata or protocol hash mismatch before download')
    logs=report/'downloads';logs.mkdir(parents=True,exist_ok=False)
    pending=list(plan['downloads']);running={};results=[];failure=None;started=time.perf_counter()
    while pending or running:
        while pending and len(running)<args.workers and not failure:
            item=pending.pop(0);identifier=item['file_id']
            stream=(logs/f'{identifier}.log').open('x',encoding='utf-8')
            command=[sys.executable,'scripts/inspect_public_data.py','--file-id',str(identifier),
                     '--selection-file',item['selection_file'],'--all-frames',
                     '--audit-dir',str(imports),'--sample-root',str(imports/'source_frames')]
            if args.max_range_bytes:
                command.extend(['--max-range-bytes',str(args.max_range_bytes)])
            command.extend(['--prior-requested-bytes',str(prior_budget.get(str(identifier),0))])
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            running[identifier]=(process,stream,item)
            print(f"Started automatic import {item['participant']}",flush=True)
        for identifier,(process,stream,item) in list(running.items()):
            code=process.poll()
            if code is None:continue
            stream.close();del running[identifier]
            results.append(dict(file_id=identifier,participant=item['participant'],exit_code=code))
            print(f"Finished import {item['participant']} exit={code}",flush=True)
            if code!=0:failure=dict(file_id=identifier,exit_code=code);break
        if failure:
            for identifier,(process,stream,item) in running.items():
                process.terminate();process.wait();stream.close()
                results.append(dict(file_id=identifier,participant=item['participant'],cancelled_due_to_peer_failure=True))
            break
        if pending or running:time.sleep(1)
    status=dict(status='stopped' if failure else 'completed',failure=failure,results=results,
                not_started_file_ids=[i['file_id'] for i in pending],runtime_seconds=time.perf_counter()-started,
                protocol_sha256=digest(protocol_path))
    new_file(report/'download_run.json',json.dumps(status,indent=2).encode('utf-8'))
    if failure:raise RuntimeError('STOP: a bounded network import failed; no automatic rerun')


if __name__=='__main__':main()
