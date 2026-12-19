"""Shared, narrowly scoped helpers for a deterministic full-batch overfit check."""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.datasets.landmark_sequences import LandmarkSequenceDataset, collate_sequences
from src.models.masked_gru import MaskedHandGRU

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def setup(config):
    if config['scope']!='development_overfit_sanity_only' or config['formal_baseline_frozen'] or config['formal_signer_split_created']:
        raise ValueError('These entry points only support the declared development sanity check')
    training=config['training']
    if training['device']!='cpu' or training['batch_policy']!='full_fitting_set_fixed_order':
        raise ValueError('This diagnostic uses deterministic CPU full-batch training')
    if not training['deterministic'] or config['dataset']['sampling']!='full':
        raise ValueError('Expected deterministic training and complete sequences')
    if config['model']!={'name':'masked_hand_gru','hidden_size':config['model']['hidden_size'],
                        'num_layers':1,'pooling':'mean_over_real_frames',
                        'input':'hand_image_relative_xyz_and_point_mask','dropout':0.0}:
        raise ValueError('Unsupported model definition')
    seed=training['seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(training['num_threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def verify_signer_roles(data):
    roles={name:set(data[name]) for name in ('fit_signers','validation_signers','test_signers')}
    for a,b in (('fit_signers','validation_signers'),('fit_signers','test_signers'),('validation_signers','test_signers')):
        if roles[a]&roles[b]:raise ValueError('Signer roles overlap')
    if roles['validation_signers'] or roles['test_signers']:
        raise ValueError('Overfit diagnostic must not create validation or test roles')
    return {name:sorted(ids) for name,ids in roles.items()}


def load_fitting_batch(config):
    data=config['dataset'];roles=verify_signer_roles(data)
    if config['evaluation']['kind']!='resubstitution_on_fitting_examples_not_heldout':
        raise ValueError('Evaluation scope must explicitly declare resubstitution')
    quality=json.loads((ROOT/data['quality_summary']).read_text(encoding='utf-8'))
    dataset=LandmarkSequenceDataset.from_directory(ROOT/data['feature_dir'],expected_hashes=quality['input_artifact_sha256'])
    class_ids=data['class_ids']
    if data['selection_rule']!='first_six_four_digit_class_ids_lexicographic' or class_ids!=sorted(dataset.class_to_index)[:6]:
        raise ValueError('Sanity class selection differs from the fixed rule')
    expected={f'{signer}/front/{c}' for signer in data['fit_signers'] for c in class_ids}
    samples=[dataset[i] for i,s in enumerate(dataset.sequence_ids) if s in expected]
    if len(samples)!=data['expected_samples'] or {s['sample_id'] for s in samples}!=expected or data['view']!='front':
        raise ValueError('Fitting examples do not match the declared participant/class combinations')
    mapping={c:i for i,c in enumerate(class_ids)}
    batch=collate_sequences(samples)
    tensors={key:torch.from_numpy(batch[key]) for key in ('hand_xyz','hand_mask','time_mask')}
    tensors['target']=torch.tensor([mapping[c] for c in batch['class_id']],dtype=torch.long)
    with (ROOT/data['labels']).open(encoding='utf-8-sig',newline='') as stream:
        labels={r[0]:r[1] for r in list(csv.reader(stream))[1:]}
    selection=dict(scope='Training and resubstitution diagnostics only; no heldout score',
                   fit_sequences=batch['sample_id'],evaluation_sequences=batch['sample_id'],
                   same_examples_for_fitting_and_evaluation=True,signer_roles=roles,
                   all_signer_role_intersections_empty=True,class_to_index=mapping,
                   labels={c:labels[c] for c in class_ids},samples=len(samples),
                   source_frames=sum(s['original_length'] for s in samples),
                   input_shape=list(tensors['hand_xyz'].shape),
                   feature_sha256=quality['input_artifact_sha256'],
                   frame_manifest_sha256=sha(ROOT/data['frame_manifest']))
    return tensors,batch,selection


def build_model(config):
    return MaskedHandGRU(len(config['dataset']['class_ids']),config['model']['hidden_size'])


def build_optimizer(model,config):
    training=config['training']
    if training['optimizer']!='Adam':raise ValueError('Unsupported optimizer')
    return torch.optim.Adam(model.parameters(),lr=training['learning_rate'],weight_decay=training['weight_decay'])


def forward(model,batch):
    return model(batch['hand_xyz'],batch['hand_mask'],batch['time_mask'])


def train_step(model,optimizer,batch,clip_norm):
    model.train();optimizer.zero_grad(set_to_none=True)
    logits=forward(model,batch)
    loss=nn.functional.cross_entropy(logits,batch['target'])
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None or not torch.isfinite(g).all() for g in grads):
        raise FloatingPointError('Missing or nonfinite gradient')
    norm=nn.utils.clip_grad_norm_(model.parameters(),clip_norm,error_if_nonfinite=True)
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite parameter after optimizer update')
    return float(loss.detach()),float(norm)


def infer(model,batch):
    model.eval()
    with torch.no_grad():
        logits=forward(model,batch)
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite logits')
        loss=nn.functional.cross_entropy(logits,batch['target'])
    return logits,float(loss)


def metrics(logits,targets,metadata,class_ids,labels):
    scores=np.asarray(logits,dtype=np.float32)
    truth=np.asarray(targets,dtype=np.int64)
    if scores.shape!=(len(truth),len(class_ids)) or not np.isfinite(scores).all():
        raise ValueError('Invalid evaluation scores')
    rank=np.argsort(-scores,axis=1,kind='stable');predicted=rank[:,0]
    confusion=np.zeros((len(class_ids),len(class_ids)),dtype=np.int64)
    np.add.at(confusion,(truth,predicted),1)
    k=min(5,len(class_ids))
    correct=predicted==truth;top5=(rank[:,:k]==truth[:,None]).any(axis=1)
    by_class=[]
    for i,c in enumerate(class_ids):
        ids=truth==i;count=int(ids.sum())
        by_class.append(dict(class_id=c,label=labels[c],samples=count,
                             top1=float(correct[ids].mean()) if count else None))
    by_signer=[]
    for signer in sorted(set(metadata['signer_id'])):
        ids=np.asarray([s==signer for s in metadata['signer_id']])
        by_signer.append(dict(signer_id=signer,samples=int(ids.sum()),top1=float(correct[ids].mean()),top5=float(top5[ids].mean())))
    return dict(scope='Fitting-set resubstitution, not heldout or signer-independent performance',
                samples=len(truth),top1=float(correct.mean()),top5=float(top5.mean()),top5_k=k,
                per_class=by_class,per_signer=by_signer,confusion_matrix=confusion.tolist(),
                confusion_convention='rows=true, columns=predicted',class_order=class_ids)
