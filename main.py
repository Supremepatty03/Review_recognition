"""Лабораторная работа 3, вариант 4. Запуск всех шести экспериментов."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import numpy as np
import pandas as pd
import torch
from src.data import load_data,token_eda
from src.embeddings import Encoder,MODELS,METHODS
from src.evaluation import evaluate,plots


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--limit-per-split',type=int,default=0,help='0 = all; otherwise stratified subset per split')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--precision',choices=['auto','fp16','fp32'],default='auto')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--short-limit',type=int,default=512)
    p.add_argument('--full-limit',type=int,default=8192)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    p.add_argument('--no-cache',action='store_true')
    return p.parse_args()


def main():
    args=args_parser()
    if args.batch_size<1 or args.limit_per_split<0 or (0<args.limit_per_split<6) or not 3<=args.short_limit<=args.full_limit<=8192:
        raise ValueError('Invalid batch size, sample size or context limits')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable; install the CUDA PyTorch build or use --device cpu')
    precision=('fp16' if device=='cuda' else 'fp32') if args.precision=='auto' else args.precision
    if device=='cpu' and precision=='fp16': raise ValueError('Use fp32 on CPU')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device=='cuda': torch.cuda.manual_seed_all(args.seed)
    args.output.mkdir(parents=True,exist_ok=True); args.cache.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer, __version__ as transformers_version
    from datasets import __version__ as datasets_version
    from sklearn import __version__ as sklearn_version
    from huggingface_hub import model_info
    # Фиксируем ревизии моделей, чтобы ключ кэша менялся при обновлении весов.
    revisions={name:model_info(MODELS[name]).sha for name in set(args.models+['bge-m3'])}
    settings={**vars(args),'device':device,'precision':precision,'python':platform.python_version(),
              'torch':torch.__version__,'transformers':transformers_version,'datasets':datasets_version,'sklearn':sklearn_version,
              'hardware':torch.cuda.get_device_name(0) if device=='cuda' else (platform.processor() or platform.machine()),'model_revisions':revisions}
    (args.output/'run_config.json').write_text(json.dumps(settings,default=str,indent=2),encoding='utf-8')
    print(f'Device: {device}; precision: {precision}; sample limit: {args.limit_per_split or "all"}',flush=True)
    clean,data=load_data(args.output,args.limit_per_split,args.seed)
    reference=AutoTokenizer.from_pretrained(MODELS['bge-m3'],revision=revisions['bge-m3'])
    data=token_eda(clean,data,reference,args.output)
    data[['row_id','split','label','tokens']].to_csv(args.output/'sample.csv',index=False)
    digest=hashlib.sha256()
    for row in data[['row_id','text','label']].itertuples(index=False,name=None):
        digest.update(json.dumps(row,ensure_ascii=False).encode()); digest.update(b'\n')
    summaries=[]; lengths=[]
    for name in dict.fromkeys(args.models):
        model_id=MODELS[name]; revision=revisions[name]
        keys={method:hashlib.sha256(json.dumps({'version':1,'data':digest.hexdigest(),'model':model_id,'revision':revision,'method':method,'short':args.short_limit,'full':args.full_limit,'precision':precision,'device':device,'hardware':settings['hardware'],'batch':args.batch_size,'torch':str(torch.__version__),'transformers':transformers_version},sort_keys=True).encode()).hexdigest() for method in METHODS}
        enc=None; ids=None
        for method in METHODS:
            print(f'\n=== {name} / {method} ===',flush=True)
            path=args.cache/f'{name}_{method}_{keys[method]}.npz'
            if path.exists() and not args.no_cache:
                with np.load(path,allow_pickle=False) as cache:
                    x=cache['embeddings']; stats=json.loads(str(cache['stats'].item()))
                if x.shape!=(len(data),1024) or not np.isfinite(x).all(): raise ValueError(f'Invalid cache {path}; use --no-cache')
                stats['cached']=True; print('Using cached embeddings; original timings retained')
            else:
                if enc is None:
                    enc=Encoder(model_id,device,precision,args.batch_size,args.short_limit,args.full_limit,revision=revision)
                    ids=enc.tokenize(data['text'].tolist())
                x,stats=enc.encode(ids,method)
                if not args.no_cache:
                    tmp=path.with_suffix('.tmp.npz'); np.savez(tmp,embeddings=x,stats=json.dumps(stats)); tmp.replace(path)
                stats['cached']=False
            a,b=evaluate(x,data,name,method,stats,args.output,args.seed); summaries.extend(a); lengths.extend(b)
            # Запись после каждого эксперимента: частичный результат не потеряется.
            summary=pd.DataFrame(summaries); by_length=pd.DataFrame(lengths)
            summary.to_csv(args.output/'metrics.csv',index=False)
            by_length.to_csv(args.output/'metrics_by_length.csv',index=False)
            print(summary.loc[summary.split.eq('test'),['model','method','accuracy','f1_macro']].to_string(index=False),flush=True)
            del x
        del enc,ids; gc.collect()
        if device=='cuda': torch.cuda.empty_cache()
    plots(summary,by_length,args.output)
    print(f'\nFinished. Results: {args.output.resolve()}')


if __name__=='__main__': main()
