"""Evaluate a local sanity checkpoint in a separate process on its fitting set."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.training.sanity import sha,write_json,setup,load_fitting_batch,build_model,infer,metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',required=True)
    # P02 dispatch begin
# Original:     parser.add_argument('--output-dir',required=True)
    parser.add_argument('--output-dir')
    parser.add_argument('--split', choices=('train','val','test'))
    parser.add_argument('--final-test', action='store_true')
    # P02 dispatch end
    args=parser.parse_args()
    started=time.perf_counter()
    config_path=(ROOT/args.config).resolve();checkpoint_path=(ROOT/args.checkpoint).resolve()
    config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    # P02 dispatch begin
    from src.training.baseline import check_evaluation_access
    try:
        check_evaluation_access(config.get('stage'), args.split or 'val', args.final_test, config.get('fold'))
    except ValueError as error:
        parser.error(str(error))
    if 'stage' in config:
        from src.training.baseline import evaluate
        result = evaluate(config_path, checkpoint_path, args.split or 'val',
                          final_test=args.final_test, output_dir=args.output_dir, config=config)
        print(json.dumps({k: result[k] for k in ('split','fold','seed','top1','top5','macro_per_class_top1')}))
        return
    if not args.output_dir or args.split is not None or args.final_test:
        parser.error('Sanity evaluation requires --output-dir and uses only its fitting subset')
    # P02 dispatch end
    setup(config)
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if checkpoint['schema_version']!=1 or checkpoint['config_sha256']!=sha(config_path):
        raise ValueError('Checkpoint and configuration disagree')
    # P02 dispatch begin
# Original:     if any(sha(ROOT/p)!=h for p,h in checkpoint['code_sha256'].items()):
    from src.training.legacy_provenance import matches_historical_source
    if not all(matches_historical_source(p,h) for p,h in checkpoint['code_sha256'].items()):
    # P02 dispatch end
        raise ValueError('Executed model/training/input source differs from checkpoint provenance')
    batch,metadata,selection=load_fitting_batch(config)
    if selection!=checkpoint['selection']:raise ValueError('Checkpoint data selection or source provenance differs')
    model=build_model(config);model.load_state_dict(checkpoint['model_state'])
    logits,loss=infer(model,batch)
    result=metrics(logits.numpy(),batch['target'].numpy(),metadata,config['dataset']['class_ids'],selection['labels'])
    with np.load(checkpoint_path.parent/'fitting_logits.npz',allow_pickle=False) as reference:
        exact=bool(np.array_equal(logits.numpy(),reference['logits'])
                   and np.array_equal(batch['target'].numpy(),reference['targets'])
                   and np.array_equal(np.asarray(metadata['sample_id']),reference['sample_ids']))
        maximum_difference=float(np.max(np.abs(logits.numpy()-reference['logits'])))
    out=(ROOT/args.output_dir).resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()):raise ValueError('Evaluation output must stay under outputs')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'metrics.json',result)
    rank=logits.argsort(dim=1,descending=True).numpy()
    class_ids=config['dataset']['class_ids']
    predictions=[dict(sample_id=sample_id,signer_id=metadata['signer_id'][i],
                      true_class=metadata['class_id'][i],predicted_class=class_ids[int(rank[i,0])],
                      top5_classes=[class_ids[int(c)] for c in rank[i,:5]])
                 for i,sample_id in enumerate(metadata['sample_id'])]
    write_json(out/'predictions.json',predictions)
    summary=dict(status='passed' if exact else 'failed',scope=result['scope'],
                 same_fitting_examples=True,independent_process_evaluation=True,
                 exact_training_process_logits=exact,maximum_logit_difference=maximum_difference,
                 cross_entropy=loss,checkpoint_sha256=sha(checkpoint_path),config_sha256=sha(config_path),
                 metrics=result,runtime_seconds=time.perf_counter()-started,
                 heldout_or_signer_independent_result=False)
    write_json(out/'summary.json',summary)
    print(json.dumps(dict(status=summary['status'],loss=loss,top1=result['top1'],top5=result['top5'],
                          exact_logits=exact,maximum_logit_difference=maximum_difference)))
    if not exact:raise RuntimeError('Separate-process predictions differ from the saved reference')


if __name__=='__main__':main()
