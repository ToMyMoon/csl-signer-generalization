"""Frozen signer roles and metadata checks for protocol v1."""
import hashlib
import json
from pathlib import Path

import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signer_partition(participants):
    people=sorted(participants)
    if people!=[f'Participant_{i:02d}' for i in range(1,11)]:
        raise ValueError('Unexpected actual Participant ID strings')
    development=people[:3]
    ranked=sorted((hashlib.sha256(('signer_split_20261130:'+p).encode()).hexdigest(),p) for p in people[3:])
    roles=dict(train=sorted(development+[p for _,p in ranked[4:]]),
               val=[p for _,p in ranked[2:4]],test=[p for _,p in ranked[:2]])
    cv_ranked=sorted((hashlib.sha256(('signer_cv_20261130:'+p).encode()).hexdigest(),p)
                     for p in people if p not in roles['test'])
    cv=[]
    for i in range(4):
        val=[p for _,p in cv_ranked[i*2:i*2+2]]
        cv.append(dict(fold=i+1,val=val,train=sorted(p for _,p in cv_ranked if p not in val)))
    return dict(participants=people,roles=roles,
                role_hash_order=[dict(participant=p,sha256=h) for h,p in ranked],
                cv_hash_order=[dict(participant=p,sha256=h) for h,p in cv_ranked],cv_folds=cv)


def load_protocol(path):
    config=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    actual=signer_partition(config['participants'])
    if any(config[k]!=v for k,v in actual.items()):
        raise ValueError('Frozen signer partition differs from SHA-256 rules')
    if config['view']!='front' or config['training_seeds']!=[0,1,2] or config['tuning_seed']!=0:
        raise ValueError('Frozen D1 or D7 changed')
    return config


def role_for(participant, protocol):
    found=[role for role,people in protocol['roles'].items() if participant in people]
    if len(found)!=1:raise ValueError('Participant has no unique frozen role')
    return found[0]
