"""Train a small source-feature RE baseline on explicit silver LINK/NO_LINK edges.

This measures association with oracle entities/anchors, not end-to-end extraction.
No unannotated candidate pair is converted into a negative label.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def binary_metrics(targets, predictions):
    tp=sum(int(t==1 and p==1) for t,p in zip(targets,predictions,strict=True))
    fp=sum(int(t==0 and p==1) for t,p in zip(targets,predictions,strict=True))
    fn=sum(int(t==1 and p==0) for t,p in zip(targets,predictions,strict=True))
    tn=sum(int(t==0 and p==0) for t,p in zip(targets,predictions,strict=True))
    return {"count":len(targets),"true_positive":tp,"false_positive":fp,"false_negative":fn,"true_negative":tn,
            "precision":tp/(tp+fp) if tp+fp else 0., "recall":tp/(tp+fn) if tp+fn else 0.,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            "accuracy":(tp+tn)/len(targets) if len(targets) else 0.}


def choose_threshold(targets, probabilities):
    # Only validation labels are used for operating-point selection.
    choices=[]
    for i in range(1,100):
        threshold=i/100
        metrics=binary_metrics(targets,[int(p>=threshold) for p in probabilities])
        choices.append((metrics["f1"],metrics["precision"],threshold))
    return max(choices)[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--seed',type=int,default=20261203)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    import numpy as np
    import torch
    from torch import nn
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    data={s:read_rows(a.dataset_dir/f're_{s}.jsonl') for s in ('train','val','test')}
    if not all(data.values()):raise ValueError('All explicit-edge splits must be non-empty.')
    owners={}
    for split,rows in data.items():
        for row in rows:
            if row['decision'] not in ('LINK','NO_LINK') or row['target']!=int(row['decision']=='LINK'):
                raise ValueError('RE only accepts explicit consistent decisions.')
            group=row['split_group']
            if group in owners and owners[group]!=split:raise ValueError('RE group leakage.')
            owners[group]=split
    features=sorted({k for row in data['train'] for k in row['features']})
    x={s:np.array([[r['features'].get(k,0.) for k in features] for r in rows],dtype='float32') for s,rows in data.items()}
    mean=x['train'].mean(axis=0);std=x['train'].std(axis=0);std[std<1e-5]=1.
    x={s:torch.from_numpy((v-mean)/std) for s,v in x.items()}
    y={s:torch.tensor([r['target'] for r in rows],dtype=torch.float32) for s,rows in data.items()}
    if len(set(y['train'].tolist()))!=2:raise ValueError('Both positive and negative training edges are required.')
    model=nn.Sequential(nn.Linear(len(features),64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    positives=float(y['train'].sum());negatives=len(y['train'])-positives
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives/positives))
    best=None;best_score=-1.;best_epoch=0;history=[];threshold=.5
    started=time.perf_counter()
    a.output_dir.mkdir(parents=True,exist_ok=False)
    for epoch in range(1,a.epochs+1):
        model.train();loss_sum=0.
        indices=torch.randperm(len(y['train']))
        for ids in indices.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x['train'][ids]).squeeze(-1),y['train'][ids])
            loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(ids)
        model.eval()
        with torch.no_grad():probs=model(x['val']).squeeze(-1).sigmoid().tolist()
        selected=choose_threshold(y['val'].tolist(),probs)
        metrics=binary_metrics(y['val'].tolist(),[int(v>=selected) for v in probs])
        item={'epoch':epoch,'train_loss':loss_sum/len(y['train']),'threshold':selected,'validation':metrics}
        history.append(item);print(json.dumps(item),flush=True)
        if metrics['f1']>best_score+1e-6:
            best_score=metrics['f1'];best_epoch=epoch;best=copy.deepcopy(model.state_dict());threshold=selected
        if epoch-best_epoch>=a.patience:break
    model.load_state_dict(best);model.eval()
    def evaluate(split):
        rows=data[split]
        with torch.no_grad():probs=model(x[split]).squeeze(-1).sigmoid().tolist()
        predictions=[int(v>=threshold) for v in probs];targets=y[split].tolist()
        result={'overall':binary_metrics(targets,predictions),
                'always_link_baseline':binary_metrics(targets,[1]*len(rows)),'by_field':{}}
        for field in sorted({r['field_key'] for r in rows}):
            ids=[i for i,r in enumerate(rows) if r['field_key']==field]
            result['by_field'][field]=binary_metrics([targets[i] for i in ids],[predictions[i] for i in ids])
        for name,predicate in [('applicant_edges',lambda r:r['subject_kind']=='APPLICANT'),
             ('multi_applicant_edges',lambda r:r['subject_kind']=='APPLICANT' and r['multi_applicant']),
             ('cross_page_applicant_edges',lambda r:r['subject_kind']=='APPLICANT' and r['cross_page'])]:
            ids=[i for i,r in enumerate(rows) if predicate(r)]
            result[name]=binary_metrics([targets[i] for i in ids],[predictions[i] for i in ids])
        if split=='test':
            with (a.output_dir/'test_predictions.jsonl').open('w',encoding='utf-8') as f:
                for row,prob,pred in zip(rows,probs,predictions,strict=True):
                    f.write(json.dumps({k:v for k,v in row.items() if k!='features'}|{'link_probability':prob,'prediction':pred})+'\n')
        return result
    results={s:evaluate(s) for s in ('val','test')}
    with torch.no_grad():
        for _ in range(10):model(x['test'][:1])
        t=time.perf_counter()
        for _ in range(100):model(x['test'][:1])
        single_ms=(time.perf_counter()-t)*10
    torch.save(model.state_dict(),a.output_dir/'model.pt')
    config={'architecture':'source_feature_mlp_64_16','features':features,'mean':mean.tolist(),'std':std.tolist(),
            'threshold':threshold,'seed':a.seed,'threads':a.threads}
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    summary={'annotation_quality':'SILVER_ASSISTANT_NOT_HUMAN_GOLD',
             'evaluation_scope':'ORACLE_ENTITIES_ANCHORS_AND_EXPLICIT_CANDIDATES_NOT_END_TO_END',
             'best_epoch':best_epoch,'epochs_run':len(history),'threshold':threshold,
             'counts':{s:len(r) for s,r in data.items()},'features':len(features),
             'elapsed_seconds':time.perf_counter()-started,'cpu_classifier_only_single_edge_ms':single_ms,
             'dataset_metadata':json.loads((a.dataset_dir/'dataset_statistics.json').read_text()),
             'validation':results['val'],'test':results['test']}
    (a.output_dir/'training_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    (a.output_dir/'training_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
