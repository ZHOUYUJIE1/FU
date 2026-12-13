"""CPU preflight for a real historical image partition (no training).
Run from repository root: python system/asr_dataset_preflight.py --dataset DATASET --target-client 5 --target-label 0
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from utils.data_utils import read_client_data, read_data
from flcore.clients.clientbase import Client
from flcore.eval_attack import _default_backdoor_trigger, backdoor_attack
from main import build_base_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--target-client', required=True, type=int)
    p.add_argument('--target-label', required=True, type=int)
    p.add_argument('--model', default='ResNet18')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=321)
    p.add_argument('--patch-size', type=int, default=3)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/'dataset'/args.dataset/'config.json').read_text())
    nc, k = int(cfg['num_clients']), int(cfg['num_classes'])
    assert 0 <= args.target_client < nc and 0 <= args.target_label < k
    assert args.batch_size > 0 and args.patch_size > 0
    for split in ('train','test'):
        for i in range(nc):
            assert (root/'dataset'/args.dataset/split/f'{i}.npz').is_file(), (split,i)
    train_raw = read_data(args.dataset,args.target_client,True)
    test_raw = read_data(args.dataset,args.target_client,False)
    train_y = np.asarray(train_raw['y'])
    test_y = np.asarray(test_raw['y'])
    assert train_y.ndim == test_y.ndim == 1
    assert len(train_y) >= args.batch_size and len(test_y)>0
    assert np.all((train_y >= 0)&(train_y < k)) and np.all((test_y >= 0)&(test_y < k))
    eligible_train = int(np.sum(train_y != args.target_label))
    eligible_test = int(np.sum(test_y != args.target_label))
    assert round(.5*eligible_train)>0 and eligible_test>0
    torch.manual_seed(args.seed)
    train = read_client_data(args.dataset,args.target_client,True,apply_train_transform=True)
    test = read_client_data(args.dataset,args.target_client,False,apply_train_transform=False)
    x,y = train[0]
    tx,ty = test[0]
    assert x.ndim == tx.ndim == 3 and x.shape[0] == tx.shape[0] == 3
    assert tuple(x.shape) == tuple(tx.shape), (x.shape,tx.shape)
    assert min(x.shape[-2:]) >= args.patch_size
    assert torch.isfinite(x).all() and torch.isfinite(tx).all()
    assert torch.equal(torch.stack([v[1] for v in train]).cpu(),torch.as_tensor(train_y,dtype=torch.long))
    assert torch.equal(torch.stack([v[1] for v in test]).cpu(),torch.as_tensor(test_y,dtype=torch.long))
    c = Client.__new__(Client)
    c.id = args.target_client
    c.num_classes = k
    c.batch_size = args.batch_size
    c.backdoor_train_poison_enabled = True
    c.backdoor_train_poison_client_id = c.id
    c.backdoor_train_poison_rate = .5
    c.backdoor_train_exclude_target_label = True
    c.backdoor_train_target_label = args.target_label
    c.backdoor_train_seed = args.seed + c.id*100003
    c.backdoor_train_patch_size = args.patch_size
    c.backdoor_train_patch_value = 1.
    c.backdoor_label_mode = 'fixed_target'
    c.backdoor_fedosd_target_client = False
    c._backdoor_train_poison_logged = False
    poisoned = c._maybe_apply_backdoor_train_poison(train)
    changed = [i for i,((a,b),(z,w)) in enumerate(zip(train,poisoned)) if int(b)!=int(w)]
    assert len(changed)==round(.5*eligible_train)
    for i in changed:
        z,w = poisoned[i]
        assert int(w)==args.target_label
        assert (z[..., -args.patch_size:, -args.patch_size:]==1).all()
    model = build_base_model(SimpleNamespace(dataset=args.dataset,num_classes=k,device='cpu'),args.model)
    model.eval()
    sample = torch.stack([z for z,w in test[:min(2,len(test))]])
    labels = torch.stack([w for z,w in test[:min(2,len(test))]])
    triggered,mapped = _default_backdoor_trigger(sample,labels,target_label=args.target_label,patch_size=args.patch_size,num_classes=k)
    with torch.no_grad():
        assert tuple(model(sample).shape)==(len(sample),k)
        assert tuple(model(triggered).shape)==(len(sample),k)
    print(json.dumps(dict(status='PASS',dataset=args.dataset,clients=nc,classes=k,alpha=cfg.get('alpha'),
        shape=list(x.shape),target_client=args.target_client,target_label=args.target_label,
        train_count=len(train),test_count=len(test),eligible_train=eligible_train,eligible_test=eligible_test,
        poisoned_count=len(changed)),indent=2))
if __name__=='__main__':
    main()
