"""Thermal AI 01 — reproducible synthetic countercurrent heat-exchanger digital twin."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json

AREA=80.0  # m², common heat transfer area basis
CP=4180.0  # J/(kg K), illustrative constant liquid heat capacity
U_REF=700.0 # W/(m² K), assumed reference clean U
R_MAX=0.004 # m² K/W, synthetic domain bound, not safety limit
HORIZON=14
FEATURES=['rf_obs','rate_7d','age_day','m_hot','m_cold','th_in','tc_in','solids_proxy']
SEED=42

def clean_u(mh,mc):
    """Illustrative clean calibration, NOT a universal heat transfer correlation."""
    return U_REF*(np.asarray(mh)/8)**0.25*(np.asarray(mc)/10)**0.25

def exchanger(mh,mc,thi,tci,u,area=AREA):
    """Counterflow epsilon-NTU, single phase, steady-state, no heat loss."""
    mh,mc,thi,tci,u=np.broadcast_arrays(*map(np.asarray,(mh,mc,thi,tci,u)))
    if np.any((mh<=0)|(mc<=0)|(u<=0)|(thi<=tci)) or area<=0:
        raise ValueError("Positive flow, UA and inlet temperature difference required")
    ch,cc=mh*CP,mc*CP
    cmin,cmax=np.minimum(ch,cc),np.maximum(ch,cc)
    cr=cmin/cmax; ntu=u*area/cmin
    e=np.exp(-ntu*(1-cr))
    eps=np.divide(1-e,1-cr*e,out=np.zeros_like(ntu,dtype=float),where=np.abs(1-cr)>1e-8)
    eps=np.where(np.abs(1-cr)<=1e-8,ntu/(1+ntu),eps)
    q=eps*cmin*(thi-tci)
    return q,thi-q/ch,tci+q/cc,eps

def lmtd(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float))
    valid=(a>0)&(b>0)
    with np.errstate(divide='ignore',invalid='ignore'):
        x=(a-b)/np.log(a/b)
    return np.where(valid,np.where(np.isclose(a,b,rtol=1e-8), (a+b)/2,x),np.nan)

def generate(n_campaigns=30,days=150,seed=SEED):
    """Synthetic campaigns, one daily steady-state snapshot; sensor noise and occasional faults."""
    rng=np.random.default_rng(seed); rows=[]
    for c in range(n_campaigns):
        rf=0.00004; factor=rng.uniform(.75,1.25)
        for d in range(days):
            mh=rng.uniform(6.5,9.5); mc=rng.uniform(8.5,12)
            thi=90+3*np.sin(d/18)+rng.normal(0,1.5); tci=24+rng.normal(0,1.3)
            solids=np.clip(.65+.18*np.sin(d/30+c)+rng.normal(0,.06),.3,1.0)
            u0=clean_u(mh,mc); u=1/(1/u0+rf)
            q,tho,tco,eps=exchanger(mh,mc,thi,tci,u)
            vals=np.array([thi,tci,tho,tco])+rng.normal(0,.08,4)
            fault=rng.random()<.012
            if fault: vals[2]+=rng.choice([-1,1])*rng.uniform(3,7)
            rows.append([c,d,mh*(1+rng.normal(0,.003)),mc*(1+rng.normal(0,.003)),*vals,solids,rf,float(q),float(u),int(fault)])
            # illustrative deposition law: growth responds to solids, temperature and hot flow
            rate=1.05e-5*factor*(solids/.65)**1.7*np.exp(.023*(thi-90))*(8/mh)**.8
            rf=min(R_MAX,rf+rate*(1+rng.uniform(-.12,.12)))
    cols=['campaign','age_day','m_hot','m_cold','th_in','tc_in','th_out','tc_out','solids_proxy','rf_true','q_true_w','u_true','fault_injected']
    return pd.DataFrame(rows,columns=cols)

def diagnose(raw):
    """Q hot/cold reconciliation; invalid records are flagged not silently corrected."""
    df=raw.copy()
    qh=df.m_hot*CP*(df.th_in-df.th_out)
    qc=df.m_cold*CP*(df.tc_out-df.tc_in)
    q=(qh+qc)/2
    closure=abs(qh-qc)/np.maximum(abs(q),1)
    dt=lmtd(df.th_in-df.tc_out,df.th_out-df.tc_in)
    u=q/(AREA*dt); u0=clean_u(df.m_hot,df.m_cold)
    raw_rf=1/u-1/u0
    ok=(df.m_hot>0)&(df.m_cold>0)&(qh>0)&(qc>0)&(q>0)&(closure<=.05)&np.isfinite(u)&(u>0)&(raw_rf>=-0.00008)&(raw_rf<=R_MAX)
    df=df.assign(q_hot_w=qh,q_cold_w=qc,q_reconciled_w=q,closure=closure,lmtd_k=dt,u_obs=u,u_clean=u0,rf_raw=raw_rf,valid=ok)
    # Small negative values can arise from noise near clean condition; preserve raw value and bound estimate.
    df['rf_obs']=np.where(ok,np.maximum(raw_rf,0),np.nan)
    df['rate_7d']=df.groupby('campaign')['rf_obs'].transform(lambda x: ((x-x.shift(7))/7).rolling(5,min_periods=3).median()).clip(lower=0)
    # Data are daily and sorted so shift(-14) is exactly 14 days; missing targets excluded.
    df['target_rf_14d']=df.groupby('campaign')['rf_obs'].shift(-HORIZON)
    df['target_true_14d']=df.groupby('campaign')['rf_true'].shift(-HORIZON)
    return df

def fit_models(df):
    d=df.dropna(subset=FEATURES+['target_rf_14d']).copy()
    # Entire independent campaigns held out; no rows from test campaigns used in training.
    tr=d[d.campaign<20].copy(); va=d[d.campaign.between(20,24)].copy(); te=d[d.campaign>=25].copy()
    assert not (set(tr.campaign)&set(va.campaign) or set(tr.campaign)&set(te.campaign) or set(va.campaign)&set(te.campaign))
    def base(x): return np.clip(x.rf_obs+HORIZON*x.rate_7d,0,R_MAX)
    def build(): return HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,l2_regularization=.01,learning_rate=.07,random_state=SEED)
    pure=build().fit(tr[FEATURES],tr.target_rf_14d*1e6)
    hybrid=build().fit(tr[FEATURES],(tr.target_rf_14d-base(tr))*1e6)
    def preds(x):
        return {'Persistence':x.rf_obs.to_numpy(),'Trend baseline':base(x).to_numpy(),
                'ML':np.clip(pure.predict(x[FEATURES])/1e6,0,R_MAX),
                'Hybrid':np.clip(base(x)+hybrid.predict(x[FEATURES])/1e6,0,R_MAX).to_numpy()}
    pv=preds(va); pt=preds(te)
    # Model choice uses only validation set; test remains independent.
    best=min(pv,key=lambda n:mean_absolute_error(va.target_rf_14d,pv[n]))
    errors=np.abs(va.target_rf_14d-pv[best]); radius=float(np.quantile(errors,.90))
    metrics=[]
    for name,p in pt.items():
        metrics.append({'model':name,'MAE_micro_rf':mean_absolute_error(te.target_rf_14d,p)*1e6,
            'RMSE_micro_rf':np.sqrt(mean_squared_error(te.target_rf_14d,p))*1e6,
            'R2':r2_score(te.target_rf_14d,p),'MAE_vs_synthetic_truth_micro_rf':mean_absolute_error(te.target_true_14d,p)*1e6,
            'validation_MAE_micro_rf':mean_absolute_error(va.target_rf_14d,pv[name])*1e6})
        te[name]=p
    te['pred_lo']=np.maximum(0,pt[best]-radius); te['pred_hi']=np.minimum(R_MAX,pt[best]+radius)
    coverage=float(((te.target_rf_14d>=te.pred_lo)&(te.target_rf_14d<=te.pred_hi)).mean())
    info={'selected_model':best,'validation_residual_q90_micro_rf':radius*1e6,'test_interval_coverage':coverage,
          'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te)}
    return pd.DataFrame(metrics),te,info

def cleaning_plan(rf,rate,mh=8,mc=10,thi=90,tci=24,tariff=180,clean_cost=2_500_000,downtime_cost=2_000_000,hours=20,horizon=90,clean_residual=.00004):
    """One optional cleaning in horizon, fixed duty conditions; backup heat replaces missing recovery.
    tariff is COP/kWh of delivered replacement thermal energy. Day 0 = today.
    Cleaning-day downtime_cost includes lost recovery/opportunity cost; avoid adding backup that day.
    """
    if not (0<=rf<=R_MAX and rate>=0 and tariff>=0 and clean_cost>=0 and downtime_cost>=0 and 0<hours<=24 and horizon>=1):
        raise ValueError("Economics input outside admissible domain")
    q0=float(exchanger(mh,mc,thi,tci,clean_u(mh,mc))[0])
    days=np.arange(horizon)
    def cost(day):
        r=np.minimum(R_MAX,rf+rate*days)
        if day<horizon:
            after=days>day
            r[after]=np.minimum(R_MAX,clean_residual+rate*(days[after]-day-1))
        q=exchanger(mh,mc,thi,tci,1/(1/clean_u(mh,mc)+r))[0]
        daily=np.maximum(0,q0-q)/1000*hours*tariff
        if day<horizon: daily[day]=clean_cost+downtime_cost
        return daily.sum()
    out=pd.DataFrame({'clean_day':np.arange(horizon+1),'cost_cop':[cost(d) for d in range(horizon+1)]})
    out.loc[out.clean_day==horizon,'action']='No cleaning'
    out.loc[out.clean_day<horizon,'action']='Clean'
    return out

def run(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    raw=generate(); df=diagnose(raw)
    metrics,te,info=fit_models(df)
    # An illustrative snapshot in held-out campaign; not selected by outcome.
    sample=te[(te.campaign==25)&(te.age_day>=75)].iloc[0]
    rate=max(0,(sample[info['selected_model']]-sample.rf_obs)/HORIZON)
    plan=cleaning_plan(sample.rf_obs,rate,mh=sample.m_hot,mc=sample.m_cold,thi=sample.th_in,tci=sample.tc_in)
    opt=plan.loc[plan.cost_cop.idxmin()]
    info.update({'data_rows':len(df),'valid_fraction':float(df.valid.mean()),'faults_injected':int(df.fault_injected.sum()),
        'injected_faults_flagged':int((~df.valid & (df.fault_injected==1)).sum()),
        'sample_campaign':int(sample.campaign),'sample_day':int(sample.age_day),'rf_now':float(sample.rf_obs),
        'rf_prediction':float(sample[info['selected_model']]),'rate':float(rate),
        'mh':float(sample.m_hot),'mc':float(sample.m_cold),'thi':float(sample.th_in),'tci':float(sample.tc_in),
        'optimal_clean_day':int(opt.clean_day),'optimal_cost_cop':float(opt.cost_cop),'no_clean_cost_cop':float(plan.iloc[-1].cost_cop),
        'savings_cop':float(plan.iloc[-1].cost_cop-opt.cost_cop)})
    raw.to_csv(output/'synthetic_campaigns.csv',index=False)
    df.to_csv(output/'diagnostics.csv',index=False)
    metrics.to_csv(output/'model_metrics.csv',index=False)
    te.to_csv(output/'heldout_predictions.csv',index=False)
    plan.to_csv(output/'cleaning_scenarios.csv',index=False)
    (output/'summary.json').write_text(json.dumps(info,indent=2))
    return df,metrics,te,info,plan

if __name__=='__main__':
    import sys
    result=run(sys.argv[1] if len(sys.argv)>1 else 'data')
    print(result[1].to_string(index=False)); print(json.dumps(result[3],indent=2))
