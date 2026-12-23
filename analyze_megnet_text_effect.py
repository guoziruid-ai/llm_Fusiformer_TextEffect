#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze four MEGNet-RoboCrys frozen-graph text ablations and compact tqdm logs.
Dependencies: numpy pandas matplotlib. No CUDA, DGL, model weights or network needed.
Run from the project root. See --help for arguments.
"""
import argparse
import base64
import gzip
import html
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODES = {'F0':'graph_only', 'F1':'graph_text', 'F2':'shuffled_text', 'F3':'zero_text'}
DEFAULT_DIRS = {
    'F0':'F0_graph_only_seed42_20261220_001730',
    'F1':'F1_graph_text_seed42_20261220_001902',
    'F2':'F2_shuffled_text_seed42_20261220_085929',
    'F3':'F3_zero_text_seed42_20261220_085929',
}
COLORS = {'F0':'#607080', 'F1':'#157F79', 'F2':'#C28033', 'F3':'#8266AE'}
LABELS = {k:f'{k} {v}' for k,v in MODES.items()}
PROGRESS = re.compile(r'^\s*(?:train\s+\d+/\d+|valid\s+\d+/\d+|frozen graph validation|final test)\s*:')
# Preserve a warning/log/traceback if tqdm and a diagnostic shared one physical line.
DIAGNOSTIC = re.compile(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\s*\|\s*(?:INFO|WARNING|ERROR|DEBUG|CRITICAL)\s*\||(?:/[^\s:\[\]<>|]+\.py:\d+:\s*\w*Warning:)|Traceback \(most recent call last\):|(?:\b\w*(?:Error|Exception|Warning):)|\b(?:ERROR|WARNING|CRITICAL)\b')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs_megnet/megnet_relaxed_text_effect'))
    for k,v in DEFAULT_DIRS.items():
        p.add_argument('--'+k.lower(),default=v,help='Run directory name under --root, or absolute path')
    p.add_argument('--output-dir',type=Path,default=None,help='New report directory (default: timestamped analysis under --root)')
    p.add_argument('--split-file',type=Path,default=Path('data/megnet_robocrys_relaxed_v1/actual_split_ids_matched.json'))
    p.add_argument('--expected-test',type=int,default=3911)
    p.add_argument('--bootstrap',type=int,default=2000,help='Paired bootstrap replicates; 0 disables CI')
    p.add_argument('--seed',type=int,default=42,help='Bootstrap seed only')
    p.add_argument('--trim-logs',action='store_true',help='Replace completed run logs in place, after a gzip backup. Default: clean copies only.')
    p.add_argument('--logs-only',action='store_true',help='Only compact logs, without prediction analysis')
    return p.parse_args()


def read_json(p,required=True):
    if not p.is_file():
        if required: raise FileNotFoundError(p)
        return {}
    with p.open(encoding='utf-8-sig') as f: return json.load(f)


def stamp(p):
    s=p.stat(); return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)


def writable_by_process(path):
    """Best-effort Linux local open-writer detection; no privileged actions."""
    if not Path('/proc').is_dir(): return False
    key=path.stat(); wanted=(key.st_dev,key.st_ino)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    st=fd.stat()
                    if (st.st_dev,st.st_ino)!=wanted: continue
                    info=(proc/'fdinfo'/fd.name).read_text()
                    m=re.search(r'^flags:\s*([0-7]+)',info,re.M)
                    if m and int(m.group(1),8)&os.O_ACCMODE in (os.O_WRONLY,os.O_RDWR): return True
                except (OSError,ValueError): continue
        except OSError: continue
    return False


def compact_log(source, dest):
    """Universal newline mode splits CR-based tqdm frames, streaming line-by-line."""
    removed=kept=0; complete=False
    with source.open('r',encoding='utf-8',errors='replace',newline=None) as src, dest.open('w',encoding='utf-8',newline='\n') as out:
        for raw in src:
            line=ANSI.sub('',raw).rstrip('\n').rstrip()
            if PROGRESS.match(line):
                m=DIAGNOSTIC.search(line)
                if not m:
                    removed+=1; continue
                line=line[m.start():]; removed+=1
            if not line.strip(): continue
            if re.search(r'\| INFO \| Total wall time:',line): complete=True
            out.write(line+'\n'); kept+=1
    return kept,removed,complete


def clean_logs(runs,out,replace):
    clean_dir=out/'clean_logs'; clean_dir.mkdir(exist_ok=True)
    reports=[]
    for k,d in runs.items():
        files=[p for p in d.iterdir() if p.is_file() and p.name.lower()=='train.log']
        if not files:
            reports.append(dict(mode=k,status='missing log')); continue
        for p in files:
            if p.is_symlink(): raise ValueError(f'Refusing symlink log: {p}')
            before=stamp(p); size=before[2]
            dest=clean_dir/f'{k}_{p.name}'
            kept,removed,complete=compact_log(p,dest)
            row=dict(mode=k,source=str(p),clean_copy=str(dest),original_bytes=size,clean_bytes=dest.stat().st_size,kept_lines=kept,removed_progress_frames=removed,status='copy only',backup='')
            if stamp(p)!=before:
                row['status']='source changed: not replaced; copy may be incomplete'
            elif replace:
                if not (complete and (d/'run_summary.json').is_file() and (d/'test_metrics.json').is_file() and (d/'test_predictions.csv').is_file()):
                    row['status']='not replaced: no completed-run evidence'
                elif writable_by_process(p):
                    row['status']='not replaced: active log writer'
                elif removed==0:
                    row['status']='not replaced: no progress frames'
                else:
                    suffix=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                    backup=p.with_name(p.name+'.original_'+suffix+'.gz')
                    fd,tmpname=tempfile.mkstemp(prefix='.'+p.name+'.',suffix='.tmp',dir=p.parent); os.close(fd)
                    tmp=Path(tmpname)
                    try:
                        with p.open('rb') as s, gzip.open(backup,'xb',compresslevel=6) as b: shutil.copyfileobj(s,b,1024*1024)
                        shutil.copyfile(dest,tmp); shutil.copymode(p,tmp)
                        if stamp(p)!=before or writable_by_process(p):
                            row['status']='not replaced: source changed or writer detected'; row['backup']=str(backup)
                        else:
                            os.replace(tmp,p); row['status']='replaced (gzip backup kept)'; row['backup']=str(backup)
                    finally:
                        tmp.unlink(missing_ok=True)
            reports.append(row)
            print(f'[LOG] {k}: {size/1048576:.2f} MiB -> {dest.stat().st_size/1048576:.2f} MiB; {removed:,} progress frames; {row["status"]}',flush=True)
    df=pd.DataFrame(reports); df.to_csv(out/'log_cleanup.csv',index=False,encoding='utf-8-sig'); return df


def load_runs(runs,a):
    warnings=[]; records={}; histories={}; preds={}; configs={}; metadata={}
    for k,d in runs.items():
        m=read_json(d/'test_metrics.json'); s=read_json(d/'run_summary.json'); c=read_json(d/'config.json'); f=read_json(d/'freeze_report.json',False)
        if m.get('mode')!=MODES[k] or c.get('mode')!=MODES[k] or s.get('mode')!=MODES[k]: raise ValueError(f'{k}: mode mismatch')
        if any(int(m.get(x,0) or 0)>0 for x in ('debug_max_train_batches','debug_max_eval_batches')) or any(int(c.get(x,0) or 0)>0 for x in ('max_train_batches','max_eval_batches')): raise ValueError(f'{k}: debug run is not a formal experiment')
        p=pd.read_csv(d/'test_predictions.csv',dtype={'material_id':str,'formula':str},keep_default_na=False)
        if not {'material_id','target','prediction'}.issubset(p.columns): raise ValueError(f'{k}: missing prediction columns')
        if p.material_id.str.strip().eq('').any() or p.material_id.duplicated().any(): raise ValueError(f'{k}: empty/duplicate material IDs')
        for col in ('target','prediction'): p[col]=pd.to_numeric(p[col],errors='raise')
        if not np.isfinite(p[['target','prediction']].to_numpy()).all(): raise ValueError(f'{k}: non-finite prediction/target')
        if len(p)!=a.expected_test or int(m.get('n_test_evaluated',m.get('n',-1)))!=len(p) or int(m.get('test_split_size',len(p)))!=len(p): raise ValueError(f'{k}: incomplete test set (rows={len(p)}, expected={a.expected_test})')
        p=p.set_index('material_id'); err=(p.prediction-p.target).to_numpy(); ae=np.abs(err); mse=float(np.mean(err**2)); mae=float(ae.mean()); rmse=math.sqrt(mse)
        for col,val in [('mae',mae),('mse',mse),('rmse',rmse)]:
            if not math.isclose(float(m[col]),val,rel_tol=1e-4,abs_tol=2e-7): warnings.append(f'{k}: test_metrics.json 的 {col} 与逐样本重算不一致 ({m[col]} vs {val:.8g})；报告采用重算值。')
        if 'absolute_error' in p and not np.allclose(pd.to_numeric(p.absolute_error),ae,rtol=1e-5,atol=2e-7): warnings.append(f'{k}: absolute_error 列不一致，已按预测重算。')
        h=pd.read_csv(d/'epoch_metrics.csv'); needed={'epoch','train_mae','val_mae','val_rmse','train_loss','val_loss','lr'}
        if not needed.issubset(h.columns): raise ValueError(f'{k}: incomplete epoch_metrics.csv')
        if h.epoch.duplicated().any(): raise ValueError(f'{k}: repeated epochs')
        h=h.sort_values('epoch'); best=int(m['best_epoch']); bestrow=h[h.epoch==best]
        if len(bestrow)!=1: raise ValueError(f'{k}: best epoch not found')
        if not math.isclose(float(bestrow.val_mae.iloc[0]),float(m['best_val_mae']),rel_tol=1e-5,abs_tol=2e-7): warnings.append(f'{k}: 最佳验证 MAE 与 epoch CSV 不一致。')
        if not np.isfinite(h[['val_mae','val_rmse']].to_numpy()).all(): raise ValueError(f'{k}: invalid validation metrics')
        ntrain=int(m.get('text_adapter_trainable_parameters',f.get('text_adapter_trainable_parameters',-1)))
        if m.get('regression_head_frozen') is not True or int(m.get('graph_frozen_parameters',0))<=0: warnings.append(f'{k}: 冻结策略无法确认。')
        expected_params={'F0':0,'F1':1689984,'F2':1689984,'F3':6144}
        if ntrain!=expected_params[k]: warnings.append(f'{k}: 可训练参数数 {ntrain} 与当前模型预期 {expected_params[k]} 不同。')
        var=float(np.sum((p.target-p.target.mean())**2)); r2=1-float(np.sum(err**2))/var if var>0 else np.nan
        records[k]=dict(mode=MODES[k],test_n=len(p),best_epoch=best,epochs_completed=int(h.epoch.max()),best_val_mae=float(m['best_val_mae']),test_mae=mae,test_rmse=rmse,test_mse=mse,r2=r2,bias=float(err.mean()),median_ae=float(np.median(ae)),p90_ae=float(np.quantile(ae,.9)),p95_ae=float(np.quantile(ae,.95)),max_ae=float(ae.max()),within_0_05_pct=float(np.mean(ae<=.05)*100),trainable_parameters=ntrain,graph_frozen_parameters=m.get('graph_frozen_parameters'),regression_head_frozen=m.get('regression_head_frozen'),wall_minutes=float(s.get('total_wall_seconds',np.nan))/60,peak_gpu_gib=float(h.get('gpu_peak_memory_gb',pd.Series([np.nan])).max()))
        histories[k]=h; preds[k]=p; configs[k]=c; metadata[k]=m
        print(f'[RUN] {k}: n={len(p)} MAE={mae:.8f} RMSE={rmse:.8f}',flush=True)
    baseline=preds['F0']; ids=baseline.index
    for k,p in preds.items():
        if set(p.index)!=set(ids): raise ValueError(f'{k}: test IDs differ from F0; paired comparison invalid')
        p=p.loc[ids]; preds[k]=p
        if not np.allclose(p.target,baseline.target,rtol=0,atol=1e-7): raise ValueError(f'{k}: target values differ from F0')
    if a.split_file.is_file():
        split=read_json(a.split_file); raw=split.get('splits',split); expected=list(map(str,raw['test']))
        if len(expected)!=len(set(expected)) or set(expected)!=set(ids): raise ValueError('Test IDs do not match the original filtered split manifest')
    else: warnings.append('未找到原划分文件：只验证了四组测试 ID 与标签一致，未独立验证划分文件。')
    for field in ('graph_checkpoint_sha256','dataset_sha256','split_sha256','target'):
        vals=[metadata[k].get(field) for k in MODES]
        if any(v is None or v=='' for v in vals): warnings.append(f'{field}: 有缺失，无法完全核实。')
        if len(set(v for v in vals if v is not None and v!=''))>1: raise ValueError(f'Inconsistent {field}: {vals}')
    for field in ('graph_frozen_parameters','regression_head_frozen'):
        if len({metadata[k].get(field) for k in MODES})>1: warnings.append(f'四组 {field} 不一致。')
    for field in ('seed','batch_size','depth','embed_dim','num_heads','edge_input_dim','triplet_input_dim','mlp_ratio','text_hidden_size','target'):
        if len({str(c.get(field)) for c in configs.values()})>1: warnings.append(f'四组配置 {field} 不一致：'+str({k:c.get(field) for k,c in configs.items()}))
    for field in ('epochs','lr','weight_decay','warmup_epochs','patience','min_delta','grad_clip','amp','deterministic'):
        if len({str(configs[k].get(field)) for k in ('F1','F2','F3')})>1: warnings.append(f'F1–F3 配置 {field} 不一致：'+str({k:configs[k].get(field) for k in ('F1','F2','F3')}))
    for field in ('skip_data_hash_check','allow_data_hash_mismatch','skip_cache_finite_check'):
        if any(c.get(field) for c in configs.values()): warnings.append(f'部分实验启用了 {field}。')
    return pd.DataFrame.from_dict(records,orient='index').rename_axis('group'), histories,preds,warnings


def comparisons(summary,preds,a,out):
    ids=preds['F0'].index; y=preds['F0'].target.to_numpy()
    table=pd.DataFrame({'material_id':ids,'target':y})
    if 'formula' in preds['F0']: table['formula']=preds['F0'].formula.to_numpy()
    for k,p in preds.items():
        table[k+'_prediction']=p.prediction.to_numpy(); table[k+'_error']=table[k+'_prediction']-y; table[k+'_ae']=table[k+'_error'].abs()
    rows=[]
    for j,other in enumerate(('F0','F2','F3')):
        diff=(table[other+'_ae']-table['F1_ae']).to_numpy(); table['gain_'+other+'_minus_F1']=diff
        ci=[np.nan,np.nan]
        if a.bootstrap>0:
            rng=np.random.default_rng(a.seed+j); means=[]
            for i in range(0,a.bootstrap,100):
                ix=rng.integers(0,len(diff),size=(min(100,a.bootstrap-i),len(diff)))
                means.extend(diff[ix].mean(axis=1))
            ci=np.quantile(means,[.025,.975])
        rows.append(dict(comparison=other+' - F1',mae_gain=float(diff.mean()),relative_gain_pct=float(diff.mean()/summary.loc[other,'test_mae']*100) if summary.loc[other,'test_mae']>0 else np.nan,ci95_low=ci[0],ci95_high=ci[1],F1_better_pct=float(np.mean(diff>1e-8)*100),F1_worse_pct=float(np.mean(diff<-1e-8)*100),tie_pct=float(np.mean(np.abs(diff)<=1e-8)*100)))
    comp=pd.DataFrame(rows)
    table.to_csv(out/'paired_predictions.csv',index=False,encoding='utf-8-sig'); comp.to_csv(out/'paired_comparisons.csv',index=False,encoding='utf-8-sig')
    table.nlargest(100,'F1_ae').to_csv(out/'F1_largest_errors.csv',index=False,encoding='utf-8-sig')
    table.nsmallest(100,'gain_F0_minus_F1').to_csv(out/'F1_worst_vs_F0.csv',index=False,encoding='utf-8-sig')
    table.nlargest(100,'gain_F0_minus_F1').to_csv(out/'F1_best_vs_F0.csv',index=False,encoding='utf-8-sig')
    # Fixed e_form bins, identical for all models; no model selection from test bins.
    bins=[-np.inf,-4,-3,-2,-1,0,np.inf]; table['energy_bin']=pd.cut(y,bins,right=False)
    binned=table.groupby('energy_bin',observed=True).agg(n=('target','size'),**{k+'_mae':(k+'_ae','mean') for k in MODES}).reset_index()
    binned.to_csv(out/'energy_bin_metrics.csv',index=False,encoding='utf-8-sig')
    return table,comp,binned


def plots(summary,hist,table,comp,binned,out):
    figures=out/'figures'; figures.mkdir(exist_ok=True); made=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    def save(fig,name,caption):
        p=figures/(name+'.png'); fig.tight_layout(); fig.savefig(p,dpi=180,bbox_inches='tight'); plt.close(fig); made.append((p,caption))
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,metric in zip(axs,('test_mae','test_rmse')):
        vals=summary.loc[list(MODES),metric]; bars=ax.bar(list(MODES),vals,color=[COLORS[k] for k in MODES]); ax.bar_label(bars,fmt='%.5f',padding=3,fontsize=9); ax.set_ylim(0,max(float(vals.max())*1.22,1e-8)); ax.set_ylabel('eV/atom'); ax.set_title(metric.replace('test_','Test ').upper())
    save(fig,'01_test_metrics','测试集 MAE / RMSE：同一测试样本、越低越好。')
    fig,axs=plt.subplots(1,2,figsize=(11,4.1))
    for k in ('F1','F2','F3'):
        h=hist[k]; axs[0].plot(h.epoch,h.train_mae,label=k,color=COLORS[k]); axs[1].plot(h.epoch,h.val_mae,label=k,color=COLORS[k]); b=h[h.epoch==summary.loc[k,'best_epoch']]; axs[1].scatter(b.epoch,b.val_mae,color=COLORS[k],s=28,zorder=4)
    axs[1].axhline(summary.loc['F0','best_val_mae'],ls='--',color=COLORS['F0'],label='F0 frozen baseline')
    for ax,title in zip(axs,('Training MAE','Validation MAE')): ax.set(xlabel='Epoch',ylabel='MAE (eV/atom)',title=title); ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'02_learning_curves','训练/验证 MAE 曲线；圆点为各组保存的最佳 epoch，F0 仅评估。')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for k in ('F1','F2','F3'):
        h=hist[k]; axs[0].plot(h.epoch,h.lr,label=k,color=COLORS[k]); axs[1].plot(h.epoch,h.val_mae-h.train_mae,label=k,color=COLORS[k])
    for ax,title,ylabel in zip(axs,('Learning rate','Validation - training MAE'),('LR','MAE gap (eV/atom)')): ax.set(xlabel='Epoch',ylabel=ylabel,title=title); ax.legend(); ax.grid(alpha=.2)
    save(fig,'03_lr_and_generalization','学习率与训练—验证误差差距；差距不等同于已证明过拟合。')
    y=table.target.to_numpy(); allp=np.concatenate([y]+[table[k+'_prediction'].to_numpy() for k in MODES]); lo,hi=float(allp.min()),float(allp.max()); pad=max((hi-lo)*.03,1e-5); lo-=pad; hi+=pad
    fig,axs=plt.subplots(2,2,figsize=(9,8),sharex=True,sharey=True)
    for ax,k in zip(axs.flat,MODES):
        ax.scatter(y,table[k+'_prediction'],s=6,alpha=.25,color=COLORS[k],rasterized=True); ax.plot([lo,hi],[lo,hi],'k--',lw=1); ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='DFT target (eV/atom)',ylabel='Prediction (eV/atom)',title=f'{LABELS[k]} | MAE={summary.loc[k,"test_mae"]:.5f}'); ax.set_aspect('equal',adjustable='box')
    save(fig,'04_parity','预测值与真实值散点图；四组使用相同坐标范围，虚线为理想预测。')
    fig,axs=plt.subplots(1,2,figsize=(11,4)); errors=np.concatenate([table[k+'_error'] for k in MODES]); cap=max(float(np.quantile(np.abs(errors),.99)),1e-5); edges=np.linspace(-cap,cap,65)
    for k in MODES:
        x=table[k+'_error'].to_numpy(); axs[0].hist(x,bins=edges,weights=np.ones(len(x))/len(x),histtype='step',lw=1.5,label=k,color=COLORS[k]); ae=np.sort(np.abs(x)); axs[1].plot(ae,np.arange(1,len(ae)+1)/len(ae),label=k,color=COLORS[k])
    axs[0].axvline(0,color='k',lw=.8,ls='--'); axs[0].set(xlabel='Signed error (eV/atom)',ylabel='Fraction of all test samples',title='Residual distribution (central 99% range)'); axs[1].set(xlabel='Absolute error (eV/atom)',ylabel='Cumulative fraction',title='Absolute-error ECDF (all samples)'); axs[1].set_xscale('symlog',linthresh=.001)
    for ax in axs: ax.legend(); ax.grid(alpha=.15)
    save(fig,'05_error_distributions','残差分布与绝对误差累积分布；左图仅显示合并误差的中心范围，右图包含全部样本。')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for k in ('F0','F2','F3'):
        x=np.sort(table['gain_'+k+'_minus_F1']); axs[0].plot(x,np.arange(1,len(x)+1)/len(x),color=COLORS[k],label=k+' - F1')
    axs[0].axvline(0,color='k',ls='--'); axs[0].set(xlabel='Absolute-error gain (eV/atom)',ylabel='Cumulative fraction',title='Paired sample gains'); axs[0].legend(fontsize=8); axs[0].set_xscale('symlog',linthresh=.001)
    for i,r in comp.iterrows():
        v=r.mae_gain; low=r.ci95_low; high=r.ci95_high; axs[1].scatter(v,i,color=COLORS[r.comparison[:2]],s=35)
        if np.isfinite(low) and np.isfinite(high): axs[1].plot([low,high],[i,i],lw=2,color=COLORS[r.comparison[:2]])
    axs[1].axvline(0,color='k',ls='--'); axs[1].set(yticks=range(len(comp)),yticklabels=comp.comparison,xlabel='MAE gain (eV/atom)',title='Paired mean gain / 95% bootstrap CI'); axs[1].invert_yaxis(); save(fig,'06_paired_effects','逐样本配对增益：正值表示 F1 更好。置信区间为测试样本重采样，不代表多随机种子训练不确定性。')
    fig,ax=plt.subplots(figsize=(10,4)); x=np.arange(len(binned)); width=.19
    for i,k in enumerate(MODES): ax.bar(x+(i-1.5)*width,binned[k+'_mae'],width,label=k,color=COLORS[k])
    ax.set_xticks(x,[f'{v}\n(n={n})' for v,n in zip(binned.energy_bin,binned.n)],rotation=15,ha='right'); ax.set(ylabel='MAE (eV/atom)',xlabel='Target formation energy (eV/atom)',title='MAE by target-energy interval'); ax.legend(ncol=4); save(fig,'07_energy_bins','按真实形成能区间统计 MAE；四组共用分箱，注意小样本区间。')
    return made


def report(summary,comp,binned,warnings,logstats,figs,out,runs,a):
    esc=html.escape
    def tab(df): return df.to_html(index=True,escape=True,border=0,float_format=lambda x:f'{x:.6g}',na_rep='—')
    def image(p,caption): return '<figure><img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'" alt="'+esc(caption)+'"><figcaption>'+esc(caption)+'</figcaption></figure>'
    interpretations=[]
    for _,r in comp.iterrows():
        k=r.comparison[:2]; gain=r.mae_gain; pct=r.relative_gain_pct
        direction='降低' if gain>0 else '升高' if gain<0 else '不变'
        reason={'F0':'相对冻结纯图基线的净性能变化','F2':'真实结构—文本对应关系相对错配的变化（两组适配器参数相同）','F3':'相对零信号条件归一化对照的变化（两组有效参数容量不同）'}[k]
        ci='未计算 CI' if not np.isfinite(r.ci95_low) else ('区间包含零' if r.ci95_low<=0<=r.ci95_high else '区间不包含零')
        interpretations.append(f'<p><b>{k} 对 F1：</b>F1 MAE {direction} {abs(gain):.6f} eV/atom（相对差 {pct:+.2f}%）；{reason}。{ci}；F1 在 {r.F1_better_pct:.2f}% 的测试样本上误差更低。</p>')
    best=summary.test_mae.idxmin(); risk='数据使用宽松结构匹配，保留 515 组重复 Robocrys 映射，按既定要求未进行跨集合重复排查；因此不能据此宣称排除了文本/结构重复泄漏。原图 checkpoint 的训练数据也需独立核查。'
    summary_cols=['mode','test_n','best_epoch','epochs_completed','best_val_mae','test_mae','test_rmse','test_mse','r2','bias','p95_ae','within_0_05_pct','trainable_parameters']
    h='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Fusiformer MEGNet 文本模态对比分析</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1160px;margin:38px auto;padding:0 24px;color:#24313d}h1,h2{line-height:1.3}h2{border-bottom:1px solid #d4dee4;padding-bottom:8px;margin-top:38px}table{border-collapse:collapse;font-size:13px;width:100%;margin:14px 0}td,th{padding:8px;border-bottom:1px solid #d9e1e5;text-align:right}th{background:#eef2f5}td:first-child,th:first-child{text-align:left}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{font-size:14px;color:#52616c}code{overflow-wrap:anywhere}.table{overflow-x:auto}p{margin:12px 0}@media print{figure{break-inside:avoid}body{margin:0;max-width:none}}</style><body>'''
    h+='<h1>Fusiformer · MEGNet–Robocrys 文本模态对比实验报告</h1><p>生成时间：'+esc(datetime.now().isoformat(timespec='seconds'))+'。指标以逐样本预测重算，验证指标取原始训练记录。形成能单位为 eV/atom，MSE 单位为 (eV/atom)²。</p>'
    h+='<h2>1. 实验设计与数据一致性</h2><p>冻结图骨干及回归头，ModernBERT 768 维离线缓存。F0 仅评估；F1 真实文本；F2 split 内打乱文本；F3 零信号，仅训练文本条件 LayerNorm。四组测试 ID 与目标值已配对验证，测试样本数 '+str(a.expected_test)+'。</p>'
    h+='<p>预期原划分过滤后 train/validation/test = 55,312 / 4,642 / 3,911。'+esc(risk)+'</p><ul>'+''.join('<li>'+k+'：<code>'+esc(str(d))+'</code></li>' for k,d in runs.items())+'</ul>'
    h+='<p><b>配置与一致性提示：</b></p>'+('<ul>'+''.join('<li>'+esc(w)+'</li>' for w in warnings)+'</ul>' if warnings else '<p>未发现程序所检查项目的配置冲突。</p>')
    h+='<h2>2. 核心指标</h2><p>本次测试 MAE 最低的组：<b>'+best+'（'+f'{summary.loc[best,"test_mae"]:.6f}'+' eV/atom）</b>。此处为测试结果描述，不用于选取 checkpoint。</p><div class="table">'+tab(summary[summary_cols])+'</div>'
    h+='<h2>3. 文本贡献与配对统计</h2><p>定义 Δ = MAE(对照组) − MAE(F1)，正值代表真实文本更好。相对改善率为 Δ/MAE(对照组)。置信区间为 '+str(a.bootstrap)+' 次配对样本 bootstrap（若为 0 则未计算），不是跨随机种子置信区间。重复结构可能使独立样本假设不充分。</p><div class="table">'+tab(comp.set_index('comparison'))+'</div>'+''.join(interpretations)
    h+='<h2>4. 可视化分析</h2>'+''.join(image(p,c) for p,c in figs)
    h+='<h2>5. 分能量区间结果与资源消耗</h2><div class="table">'+tab(binned.set_index('energy_bin'))+'</div><div class="table">'+tab(summary[['epochs_completed','wall_minutes','peak_gpu_gib','trainable_parameters','graph_frozen_parameters']])+'</div>'
    h+='<h2>6. 日志裁剪</h2><p>只删除识别为 tqdm 的 train/valid/final test 进度帧；保留时间戳、epoch、最佳模型、最终指标、警告、异常堆栈及其他非进度内容。原位替换需显式启用，且检查任务结束证据与活动写入；备份为 gzip。</p><div class="table">'+tab(logstats.drop(columns=['source','clean_copy','backup'],errors='ignore'))+'</div>'
    h+='<h2>7. 结论边界</h2><p>F1–F2 是检验文本与结构配对关系的主要对照；F1–F0 同时包含新增适配器及训练带来的影响；F1–F3 同时改变信号和可训练参数容量。单次 seed 的结果不能证明跨种子稳定性。CFID 数值描述符未参与这四组实验。建议后续重复种子并报告均值及方差。</p><p>补充文件：summary.csv、paired_comparisons.csv、paired_predictions.csv、energy_bin_metrics.csv、F1_largest_errors.csv、F1_best_vs_F0.csv、F1_worst_vs_F0.csv 及 figures/。</p></body></html>'
    (out/'analysis_report.html').write_text(h,encoding='utf-8')


def main():
    a=args(); root=a.root.resolve(); runs={k:(root/getattr(a,k.lower())).resolve() for k in MODES}
    if len(set(runs.values()))!=4: raise ValueError('Four distinct run directories required')
    for k,d in runs.items():
        if not d.is_dir(): raise FileNotFoundError(f'{k}: {d}')
    if a.expected_test<1 or a.bootstrap<0: raise ValueError('Invalid expected-test/bootstrap')
    out=(a.output_dir or root/('analysis_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if out in runs.values(): raise ValueError('Output must be separate from the run directories')
    out.mkdir(parents=True,exist_ok=False)
    print('Analysis output:',out,flush=True)
    logstats=clean_logs(runs,out,a.trim_logs)
    if a.logs_only: print('Log cleanup finished:',out); return
    summary,hist,preds,warnings=load_runs(runs,a)
    summary.to_csv(out/'summary.csv',encoding='utf-8-sig')
    comp_table,comp,binned=comparisons(summary,preds,a,out)
    figs=plots(summary,hist,comp_table,comp,binned,out)
    report(summary,comp,binned,warnings,logstats,figs,out,runs,a)
    (out/'analysis_checks.json').write_text(json.dumps({'runs':{k:str(d) for k,d in runs.items()},'warnings':warnings,'paired_test_ids':True,'expected_test':a.expected_test,'bootstrap':a.bootstrap,'seed':a.seed},ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary[['test_mae','test_rmse','best_epoch']].to_string()); print(comp.to_string(index=False)); print('REPORT:',out/'analysis_report.html',flush=True)

if __name__=='__main__': main()
