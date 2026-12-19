"""Run only a declared development-set overfit sanity check."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.training.sanity import (sha,write_json,setup,load_fitting_batch,build_model,
                                 build_optimizer,train_step,infer,metrics)


def save_checkpoint(path,model,optimizer,epoch,config,config_sha,selection,code_hashes):
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema_version=1,epoch=epoch,model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),torch_rng_state=torch.get_rng_state(),
                    config=config,config_sha256=config_sha,selection=selection,
                    code_sha256=code_hashes,torch_version=str(torch.__version__)),path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    # P02 dispatch begin
    parser.add_argument('--output-dir',help='Override the output of a development sanity replay')
    # P02 dispatch end
    args=parser.parse_args()
    config_path=(ROOT/args.config).resolve()
    config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    # P02 dispatch begin
    if 'stage' in config:
        if args.output_dir:
            parser.error('Formal runs specify output_dir in their YAML configuration')
        from src.training.baseline import fit
        result = fit(config_path, config)
        print(json.dumps({k: result[k] for k in ('seed','fold','best_epoch','best_val_top1','seconds')}))
        return
    # P02 dispatch end
    setup(config)
    out=(ROOT/config['output_dir']).resolve()
    # P02 dispatch begin
    if args.output_dir:
        out = (ROOT / args.output_dir).resolve()
    # P02 dispatch end
    if not out.is_relative_to((ROOT/'outputs').resolve()):raise ValueError('Output must stay under outputs')
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    protected=[]
    for name in ('data/raw/nationalcsl_dp_v3','data/processed/development_pool_v2_20261111',config['dataset']['feature_dir'],'data/splits'):
        protected.extend(p for p in (ROOT/name).rglob('*') if p.is_file())
    protected.extend(p for p in (ROOT/'configs').glob('*.yaml'))
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    write_json(out/'source_before.json',before)
    (out/'config.yaml').write_bytes(config_path.read_bytes())
    try:
        batch,metadata,selection=load_fitting_batch(config)
        write_json(out/'selection.json',selection)
        model=build_model(config);optimizer=build_optimizer(model,config)
        initial_logits,initial_loss=infer(model,batch)
        class_ids=config['dataset']['class_ids']
        initial_metrics=metrics(initial_logits.numpy(),batch['target'].numpy(),metadata,class_ids,selection['labels'])
        code_paths=('scripts/train.py','scripts/evaluate.py','src/models/masked_gru.py',
                    'src/training/sanity.py','src/datasets/landmark_sequences.py')
        code_hashes={p:sha(ROOT/p) for p in code_paths}
        config_sha=sha(config_path)
        epochs=config['training']['epochs'];midpoint=config['training']['midpoint_epoch']
        if not 0<midpoint<epochs:raise ValueError('Midpoint must be inside the fixed training budget')
        history=[dict(epoch=0,loss=initial_loss,top1=initial_metrics['top1'],gradient_norm=None)]
        norms=[]
        fit_started=time.perf_counter()
        for epoch in range(1,epochs+1):
            _,norm=train_step(model,optimizer,batch,config['training']['gradient_clip_norm'])
            norms.append(norm)
            if epoch==midpoint:
                save_checkpoint(out/'checkpoint_mid.pt',model,optimizer,epoch,config,config_sha,selection,code_hashes)
            if epoch % config['training']['log_every']==0 or epoch==epochs:
                scores,loss=infer(model,batch)
                accuracy=float((scores.argmax(dim=1)==batch['target']).float().mean())
                history.append(dict(epoch=epoch,loss=loss,top1=accuracy,gradient_norm=norm))
                print(f'epoch={epoch} fitting_loss={loss:.6f} fitting_top1={accuracy:.3f}',flush=True)
        fit_seconds=time.perf_counter()-fit_started
        final_logits,final_loss=infer(model,batch)
        final_metrics=metrics(final_logits.numpy(),batch['target'].numpy(),metadata,class_ids,selection['labels'])
        save_checkpoint(out/'checkpoint_final.pt',model,optimizer,epochs,config,config_sha,selection,code_hashes)
        final_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        restored=build_model(config)
        final_checkpoint=torch.load(out/'checkpoint_final.pt',map_location='cpu',weights_only=True)
        restored.load_state_dict(final_checkpoint['model_state'])
        restored_logits,_=infer(restored,batch)
        exact_restore=torch.equal(final_logits,restored_logits)
        # Exercise actual optimizer/epoch restoration and replay the remaining steps.
        mid=torch.load(out/'checkpoint_mid.pt',map_location='cpu',weights_only=True)
        resumed=build_model(config);resumed_optimizer=build_optimizer(resumed,config)
        resumed.load_state_dict(mid['model_state']);resumed_optimizer.load_state_dict(mid['optimizer_state'])
        torch.set_rng_state(mid['torch_rng_state'])
        resume_started=time.perf_counter()
        for epoch in range(mid['epoch']+1,epochs+1):
            train_step(resumed,resumed_optimizer,batch,config['training']['gradient_clip_norm'])
        resume_seconds=time.perf_counter()-resume_started
        resumed_logits,_=infer(resumed,batch)
        exact_resume=all(torch.equal(v,resumed.state_dict()[k]) for k,v in final_state.items())
        source_unchanged=all((ROOT/p).is_file() and sha(ROOT/p)==h for p,h in before.items())
        raw_before={Path(p).as_posix() for p in before if Path(p).as_posix().startswith('data/raw/')}
        raw_after={p.relative_to(ROOT).as_posix() for p in (ROOT/'data/raw/nationalcsl_dp_v3').rglob('*') if p.is_file()}
        checks=dict(forward_loss_and_gradients_finite=True,nonzero_initial_gradients=norms[0]>0,
                    loss_decreased=final_loss<initial_loss*config['checks']['max_final_to_initial_loss_ratio'],
                    fitting_accuracy_reached=final_metrics['top1']>=config['checks']['minimum_training_top1'],
                    exact_checkpoint_restore_logits=exact_restore,
                    exact_resumed_final_parameters=exact_resume,
                    exact_resumed_final_logits=torch.equal(final_logits,resumed_logits),
                    sources_unchanged=source_unchanged and raw_before==raw_after)
        np.savez_compressed(out/'fitting_logits.npz',logits=final_logits.numpy(),
                            targets=batch['target'].numpy(),sample_ids=np.asarray(metadata['sample_id']))
        with (out/'history.csv').open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
        write_json(out/'training_metrics.json',final_metrics)
        summary=dict(scope=config['scope'],status='passed' if all(checks.values()) else 'failed',
                     checks=checks,initial_loss=initial_loss,final_loss=final_loss,
                     initial_top1=initial_metrics['top1'],fitting_metrics=final_metrics,
                     epochs=epochs,resume_from_epoch=mid['epoch'],finite_gradient_steps=epochs,
                     resumed_finite_gradient_steps=epochs-mid['epoch'],
                     gradient_norm_min=min(norms),gradient_norm_max=max(norms),
                     parameter_count=sum(p.numel() for p in model.parameters()),
                     fit_seconds=fit_seconds,resume_replay_seconds=resume_seconds,
                     total_seconds_before_report=time.perf_counter()-started,
                     maximum_restore_logit_difference=float((final_logits-restored_logits).abs().max()),
                     maximum_resume_logit_difference=float((final_logits-resumed_logits).abs().max()),
                     selection=selection,config_sha256=config_sha,code_sha256=code_hashes,
                     checkpoint_sha256=sha(out/'checkpoint_final.pt'),
                     environment=dict(python=platform.python_version(),platform=platform.platform(),
                                      torch=str(torch.__version__),numpy=np.__version__,device='cpu',
                                      threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled()),
                     heldout_or_signer_independent_result=False,independent_evaluation_status='pending_separate_process')
        write_json(out/'summary.json',summary)
        print(json.dumps(dict(status=summary['status'],initial_loss=initial_loss,final_loss=final_loss,
                              fitting_top1=final_metrics['top1'],checks=checks,fit_seconds=fit_seconds)))
        if not all(checks.values()):raise RuntimeError('A declared sanity acceptance check failed; see summary.json')
    except Exception as error:
        write_json(out/'failure.json',dict(type=type(error).__name__,message=str(error)))
        raise


if __name__=='__main__':main()
