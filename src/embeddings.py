"""Три стратегии на уровне токенов; CLS pooling, L2-нормализация."""
import gc
import time
import numpy as np
import torch
from tqdm import tqdm

MODELS={'bge-m3':'BAAI/bge-m3','user-bge-m3':'deepvk/USER-bge-m3'}
METHODS=('truncation','chunking','full_context')


def split_tokens(ids, method, short_payload, full_payload):
    if method=='truncation': return [ids[:short_payload]]
    if method=='full_context': return [ids[:full_payload]]
    if method=='chunking': return [ids[i:i+short_payload] for i in range(0,len(ids),short_payload)] or [[]]
    raise ValueError(method)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def aggregate(vectors, owners, size):
    result=np.zeros((size,vectors.shape[1]),dtype=np.float32)
    counts=np.bincount(owners,minlength=size)
    if np.any(counts==0): raise ValueError('Missing document embedding')
    np.add.at(result,owners,vectors)
    return normalize(result/counts[:,None]).astype(np.float32)


class Encoder:
    def __init__(self, model_id, device, precision, batch_size, short_limit, full_limit, revision=None):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision)
        self.tokenizer.padding_side='right'; self.tokenizer.truncation_side='right'
        self.device=torch.device(device); self.batch_size=batch_size
        dtype=torch.float16 if precision=='fp16' else torch.float32
        self.model=AutoModel.from_pretrained(model_id,revision=revision,torch_dtype=dtype).to(self.device).eval()
        self.dim=self.model.config.hidden_size
        self.special=self.tokenizer.num_special_tokens_to_add(pair=False)
        self.short_limit=short_limit; self.full_limit=full_limit
        # XLM-R uses position indices starting after padding_idx.
        capacity=self.model.config.max_position_embeddings-self.model.config.pad_token_id-1
        if not self.special<short_limit<=full_limit<=min(8192,capacity):
            raise ValueError(f'Invalid context limits; max={capacity}')

    def tokenize(self,texts):
        all_ids=[]
        for i in tqdm(range(0,len(texts),128),desc='Tokenization'):
            all_ids.extend(self.tokenizer(texts[i:i+128],add_special_tokens=False,truncation=False,verbose=False)['input_ids'])
        return all_ids

    @torch.inference_mode()
    def forward(self, sequences):
        features=[{'input_ids':self.tokenizer.build_inputs_with_special_tokens(ids)} for ids in sequences]
        batch=self.tokenizer.pad(features,padding=True,return_attention_mask=True,return_tensors='pt')
        batch={k:v.to(self.device) for k,v in batch.items()}
        hidden=self.model(**batch).last_hidden_state[:,0,:].float()
        return torch.nn.functional.normalize(hidden,p=2,dim=1).cpu().numpy()

    def safe_forward(self,sequences):
        try:
            return self.forward(sequences)
        except torch.cuda.OutOfMemoryError:
            if len(sequences)==1:
                raise RuntimeError('One sequence does not fit GPU memory. Try --device cpu or a smaller --full-limit (report this change).') from None
        gc.collect(); torch.cuda.empty_cache()
        mid=len(sequences)//2
        return np.concatenate([self.safe_forward(sequences[:mid]),self.safe_forward(sequences[mid:])])

    def encode(self, all_ids, method):
        if self.device.type=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(self.device)
        start=time.perf_counter()
        short=self.short_limit-self.special; full=self.full_limit-self.special
        seqs=[]; owners=[]
        for i, ids in enumerate(all_ids):
            chunks=split_tokens(ids,method,short,full)
            seqs.extend(chunks); owners.extend([i]*len(chunks))
        owners=np.asarray(owners,dtype=np.int64)
        order=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
        # Сортировка уменьшает padding. Длинные последовательности идут малыми батчами.
        vectors=np.empty((len(seqs),self.dim),dtype=np.float32)
        pos=0
        with tqdm(total=len(seqs),desc=method) as bar:
            while pos<len(order):
                length=len(seqs[order[pos]])+self.special
                size=min(self.batch_size,max(1,4096//max(length,1)))
                # Ограничиваем длину самого длинного элемента батча.
                while size>1 and (len(seqs[order[min(pos+size,len(order))-1]])+self.special)*size>4096:
                    size//=2
                ids=order[pos:pos+size]
                vectors[ids]=self.safe_forward([seqs[i] for i in ids])
                pos+=len(ids); bar.update(len(ids))
        result=aggregate(vectors,owners,len(all_ids))
        if self.device.type=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        lengths=np.array([len(ids) for ids in all_ids])
        cap=short if method=='truncation' else full
        stats={'embedding_seconds':elapsed,'texts_per_second':len(all_ids)/max(elapsed,1e-9),
               'peak_vram_mb':torch.cuda.max_memory_allocated(self.device)/1024**2 if self.device.type=='cuda' else None,
               'sequences':len(seqs),'truncated_documents':int((lengths>cap).sum()) if method!='chunking' else 0,
               'tokens_dropped':int(np.maximum(lengths-cap,0).sum()) if method!='chunking' else 0}
        if not np.isfinite(result).all(): raise ValueError('Non-finite embedding values; try fp32')
        return result,stats
