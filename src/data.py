"""Загрузка, очистка, EDA и фиксированные выборки."""
import json
import re
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

DATASET = 'ai-forever/kinopoisk-sentiment-classification'
LABELS = [0, 1, 2]
NAMES = ['Bad', 'Neutral', 'Good']
RU = ['Отрицательный', 'Нейтральный', 'Положительный']


def clean_frames(frames):
    raw = pd.concat([frame.assign(split=name) for name, frame in frames.items()], ignore_index=True)
    raw['text'] = raw['text'].fillna('').astype(str).map(lambda t: t.strip())
    raw['key'] = raw['text'].map(lambda t: re.sub(r'\s+', ' ', t).casefold())
    valid = raw.loc[raw['key'].ne('') & raw['label'].isin(LABELS)].copy()
    conflicting = valid.groupby('key')['label'].nunique()
    conflicts = set(conflicting[conflicting > 1].index)
    # Удаляем все неоднозначно размеченные копии. При совпадении train/test
    # сохраняем train; тестовая выборка не содержит увиденных при обучении текстов.
    consistent = valid.loc[~valid['key'].isin(conflicts)].copy()
    priority = {'train': 0, 'validation': 1, 'test': 2}
    clean = consistent.assign(priority=consistent['split'].map(priority)).sort_values('priority', kind='stable')
    clean = clean.drop_duplicates('key').drop(columns=['priority', 'key']).reset_index(drop=True)
    stats = {'raw_rows': len(raw), 'invalid_rows': len(raw)-len(valid),
             'duplicate_extra_rows': int(valid['key'].duplicated().sum()),
             'duplicate_groups': int((valid.groupby('key').size()>1).sum()),
             'cross_split_duplicate_groups': int((valid.groupby('key')['split'].nunique()>1).sum()),
             'conflicting_groups': len(conflicts), 'conflicting_rows': len(valid)-len(consistent),
             'consistent_duplicate_rows_removed': len(consistent)-len(clean), 'clean_rows': len(clean)}
    return raw.drop(columns='key'), clean, stats


def load_data(out, limit, seed):
    from datasets import load_dataset
    ds = load_dataset(DATASET)
    if not {'train','test'}.issubset(ds.keys()):
        raise ValueError(f'Expected train/test, got {list(ds.keys())}')
    frames = {name: ds[name].to_pandas() for name in ('train','validation','test') if name in ds}
    for frame in frames.values():
        if 'label_text' in frame:
            pairs = frame[['label','label_text']].drop_duplicates()
            if any(NAMES[int(row.label)].casefold() != str(row.label_text).casefold() for row in pairs.itertuples()):
                raise ValueError('Unexpected label mapping')
    raw, clean, stats = clean_frames(frames)
    eda = out / 'eda'; eda.mkdir(parents=True, exist_ok=True)
    for name, frame in [('raw',raw),('clean',clean)]:
        valid = frame[frame['label'].isin(LABELS) & frame['text'].ne('')].copy()
        valid['chars'] = valid['text'].str.len()
        valid['words'] = valid['text'].str.split().str.len()
        pd.crosstab(valid['split'], valid['label']).reindex(columns=LABELS, fill_value=0).to_csv(eda/f'{name}_class_counts.csv')
        valid.groupby('label')[['chars','words']].describe().to_csv(eda/f'{name}_length_stats.csv')
    (eda/'summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    clean['words'] = clean['text'].str.split().str.len()
    fig, ax = plt.subplots(figsize=(7,4))
    clean['label'].value_counts().reindex(LABELS,fill_value=0).plot.bar(ax=ax,rot=0)
    ax.set_xticklabels(NAMES); ax.set_ylabel('Reviews'); ax.set_title('Class distribution (clean dataset)')
    fig.tight_layout(); fig.savefig(eda/'classes.png',dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    for label, name in zip(LABELS,NAMES):
        ax.hist(clean.loc[clean.label==label,'words'],bins=40,alpha=.45,label=name)
    ax.set_xlabel('Words'); ax.set_ylabel('Reviews'); ax.legend(); fig.tight_layout(); fig.savefig(eda/'word_lengths.png',dpi=150); plt.close(fig)
    # Сохраняем исходную пунктуацию, регистр и отрицания для моделей.
    sample = clean.groupby('label',group_keys=False).head(3)
    sample[['split','label','text']].to_csv(eda/'examples.csv',index=False,encoding='utf-8-sig')
    features = clean.groupby('label')['text'].agg(
        negation_rate=lambda s:s.str.contains(r'\b(?:не|нет|ни)\b',case=False,regex=True).mean(),
        exclamation_rate=lambda s:s.str.contains('!',regex=False).mean(),
        question_rate=lambda s:s.str.contains('?',regex=False).mean())
    features.to_csv(eda/'text_features.csv')
    selected=[]
    for name, frame in clean.groupby('split',sort=False):
        if limit and len(frame)>limit:
            frame,_=train_test_split(frame,train_size=limit,stratify=frame['label'],random_state=seed)
        if set(frame['label']) != set(LABELS):
            raise ValueError(f'Split {name} has missing classes')
        selected.append(frame)
    data=pd.concat(selected,ignore_index=True)
    data['row_id']=data['split']+':'+data['id'].astype(str) if 'id' in data else data.index.astype(str)
    if data['row_id'].duplicated().any():
        data['row_id']=data.index.astype(str)
    return clean, data


def token_eda(clean, data, tokenizer, out):
    def lengths(texts):
        result=[]
        for start in range(0,len(texts),128):
            ids=tokenizer(texts[start:start+128],add_special_tokens=False,truncation=False,verbose=False)['input_ids']
            result.extend(len(seq)+tokenizer.num_special_tokens_to_add(pair=False) for seq in ids)
        return result
    clean=clean.copy(); clean['tokens']=lengths(clean['text'].tolist())
    data=data.copy(); data['tokens']=lengths(data['text'].tolist())
    eda=out/'eda'
    clean.groupby('label')['tokens'].describe().to_csv(eda/'token_length_stats.csv')
    pd.crosstab(pd.cut(clean['tokens'],[0,256,512,1024,2048,8192,float('inf')]),clean['label']).to_csv(eda/'token_length_counts.csv')
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(clean['tokens'],bins=60); ax.axvline(512,color='red',linestyle='--',label='512 tokens'); ax.set_xlabel('BGE-M3 tokens (including special tokens)'); ax.set_ylabel('Reviews'); ax.legend(); fig.tight_layout(); fig.savefig(eda/'token_lengths.png',dpi=150); plt.close(fig)
    return data
