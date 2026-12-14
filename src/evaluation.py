"""Обучение, метрики, анализ ошибок и графики."""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix,ConfusionMatrixDisplay
import joblib
from .data import LABELS,NAMES

BINS=[0,256,512,1024,2048,8192,float('inf')]
BIN_NAMES=['<=256','257-512','513-1024','1025-2048','2049-8192','>8192']


def metrics(y,p, present_only=False):
    labels=sorted(set(y)) if present_only else LABELS
    pr,re,f1,_=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    return {'accuracy':accuracy_score(y,p),'precision_macro':pr,'recall_macro':re,'f1_macro':f1,'n':len(y)}


def evaluate(x,data,model,method,stats,out,seed):
    folder=out/'experiments'/model/method; folder.mkdir(parents=True,exist_ok=True)
    train=data['split'].eq('train').to_numpy()
    clf=LogisticRegression(C=1.0,max_iter=2000,random_state=seed)
    start=time.perf_counter(); clf.fit(x[train],data.loc[train,'label']); fit_seconds=time.perf_counter()-start
    joblib.dump(clf,folder/'classifier.joblib')
    summary=[]; by_length=[]
    for split in ['validation','test']:
        mask=data['split'].eq(split).to_numpy()
        if not mask.any(): continue
        df=data.loc[mask,['row_id','text','label','tokens']].copy()
        df['prediction']=clf.predict(x[mask]); df['confidence']=clf.predict_proba(x[mask]).max(axis=1)
        df['correct']=df.label.eq(df.prediction)
        df['length_group']=pd.cut(df.tokens,BINS,labels=BIN_NAMES)
        summary.append({'model':model,'method':method,'split':split,**metrics(df.label,df.prediction),**stats,'fit_seconds':fit_seconds})
        report=classification_report(df.label,df.prediction,labels=LABELS,target_names=NAMES,output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(folder/f'{split}_report.csv')
        df.to_csv(folder/f'{split}_predictions.csv',index=False,encoding='utf-8-sig')
        df.loc[~df.correct].sort_values('confidence',ascending=False).to_csv(folder/f'{split}_errors.csv',index=False,encoding='utf-8-sig')
        if split!='test': continue
        cm=confusion_matrix(df.label,df.prediction,labels=LABELS)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(folder/'confusion.csv')
        fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=NAMES).plot(ax=ax,colorbar=False); ax.set_title(f'{model} / {method}'); fig.tight_layout(); fig.savefig(folder/'confusion.png',dpi=150); plt.close(fig)
        for group, part in df.groupby('length_group',observed=False):
            if part.empty:
                by_length.append({'model':model,'method':method,'length_group':str(group),'n':0,'accuracy':np.nan,'f1_macro':np.nan,'classes_present':0}); continue
            # Macro-F1 по всем 3 классам сопоставим только там, где все они есть.
            scores=metrics(part.label,part.prediction)
            present=part.label.nunique()
            if present<3: scores['f1_macro']=np.nan
            by_length.append({'model':model,'method':method,'length_group':str(group),**scores,'classes_present':present})
    return summary,by_length


def plots(summary,lengths,out):
    test=summary[summary.split=='test'].copy()
    for metric in ['accuracy','f1_macro','embedding_seconds','texts_per_second']:
        fig,ax=plt.subplots(figsize=(9,4.5))
        test.pivot(index='method',columns='model',values=metric).reindex(['truncation','chunking','full_context']).plot.bar(ax=ax,rot=0)
        ax.set_ylabel(metric); ax.set_xlabel(''); ax.set_title('Test quality' if metric in ('accuracy','f1_macro') else 'Embedding cost (all selected splits)')
        if metric in ('accuracy','f1_macro'): ax.set_ylim(0,1)
        fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=150); plt.close(fig)
    for metric in ['accuracy','f1_macro']:
        fig,ax=plt.subplots(figsize=(10,5))
        for (model,method),part in lengths.groupby(['model','method']):
            values=part.set_index('length_group')[metric].reindex(BIN_NAMES)
            ax.plot(BIN_NAMES,values,marker='o',label=f'{model}: {method}')
        ax.set_ylim(0,1); ax.set_ylabel(metric); ax.set_xlabel('Review length (BGE-M3 tokens)'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'{metric}_by_length.png',dpi=150); plt.close(fig)
    # Парное сравнение ошибок на одних и тех же отзывах.
    merged=None
    for row in test.itertuples():
        p=pd.read_csv(out/'experiments'/row.model/row.method/'test_predictions.csv')
        col=f'{row.model}__{row.method}'
        p=p[['row_id','label','tokens','text','prediction']].rename(columns={'prediction':col})
        merged=p if merged is None else merged.merge(p[['row_id',col]],on='row_id',validate='one_to_one')
    pred_cols=[c for c in merged if '__' in c]
    merged['error_count']=merged[pred_cols].ne(merged.label,axis=0).sum(axis=1)
    merged.sort_values('error_count',ascending=False).to_csv(out/'paired_errors.csv',index=False,encoding='utf-8-sig')
