import sys,json,base64,io,contextlib
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from thermal_ai import *
df,metrics,te,info,plan=run(ROOT/'data')
plt.style.use('seaborn-v0_8-whitegrid')
fig,ax=plt.subplots(2,2,figsize=(13,8))
p=te[te.campaign==25]
ax[0,0].plot(p.age_day,p.target_rf_14d*1e6,label='Observed at t+14',color='#18223e')
ax[0,0].plot(p.age_day,p.Hybrid*1e6,label='Hybrid forecast',color='#00a68c')
ax[0,0].fill_between(p.age_day,p.pred_lo*1e6,p.pred_hi*1e6,color='#00a68c',alpha=.18,label='Empirical band')
ax[0,0].set(xlabel='Forecast origin (day)',ylabel='14-day Rf (10^-6 m² K/W)',title='Held-out campaign 25');ax[0,0].legend(fontsize=8)
ax[0,1].bar(metrics.model,metrics.MAE_micro_rf,color=['#a6b4c6','#859db8','#476f98','#00a68c']);ax[0,1].set(ylabel='MAE (10^-6 m² K/W)',title='Independent test model error');ax[0,1].tick_params(axis='x',rotation=15)
ax[1,0].plot(plan.clean_day,plan.cost_cop/1e6,color='#193955');ax[1,0].scatter(info['optimal_clean_day'],info['optimal_cost_cop']/1e6,color='#00a68c',zorder=3);ax[1,0].set(xlabel='Cleaning day (90 = no cleaning)',ylabel='Cost (million COP)',title='90-day economic scenarios')
s=df[df.campaign==25];ax[1,1].plot(s.age_day,s.u_clean,color='#a6b4c6',label='Clean U');ax[1,1].plot(s.age_day,s.u_obs.where(s.valid),color='#193955',label='Estimated U');ax[1,1].set(xlabel='Campaign day',ylabel='U (W/m² K)',title='Thermal degradation');ax[1,1].legend()
ax[0,0].set_ylabel('Rf (10^-6 m² K/W)')
fig.suptitle('THERMAL AI 01 | Synthetic industrial demonstration',fontsize=16,fontweight='bold');fig.tight_layout();fig.savefig(ROOT/'reports'/'technical_results.png',dpi=150);plt.close(fig)
# Standalone notebook: standard notebook JSON; code cells executed in order and outputs captured.
cells=[];env={}
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
def code(s,plot=False):
    count=sum(c['cell_type']=='code' for c in cells)+1; buf=io.StringIO()
    with contextlib.redirect_stdout(buf):exec(compile(s,'<notebook>','exec'),env)
    outputs=[]
    if buf.getvalue():outputs.append({'output_type':'stream','name':'stdout','text':buf.getvalue().splitlines(keepends=True)})
    if plot:
        b=io.BytesIO();env['plt'].gcf().savefig(b,format='png',dpi=125,bbox_inches='tight')
        outputs.append({'output_type':'display_data','data':{'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':['<Matplotlib figure>']},'metadata':{}})
        env['plt'].close('all')
    cells.append({'cell_type':'code','execution_count':count,'metadata':{},'outputs':outputs,'source':s.splitlines(keepends=True)})
md(r"""# THERMAL AI 01 | Hybrid digital model for heat exchanger fouling
**Proyecto profesional B2B · Ingeniería Química + IA · prototipo con datos sintéticos**

## 1. Objetivo y alcance
Predecir la resistencia de ensuciamiento a 14 días y comparar fechas de limpieza considerando costos. No son mediciones industriales ni recomendaciones de operación real. Se supone flujo líquido monofásico contracorriente, estado estacionario por día, sin pérdida al ambiente, área de 80 m², Cp constante 4.18 kJ/(kg K) y U limpio de referencia de 700 W/(m² K). La calibración limpia dependiente del caudal es una hipótesis de simulación. Las campañas duran 150 días y poseen factores de deposición independientes. Todas las tarifas son hipótesis editables.

### Ecuaciones
Calor positivo del lado caliente al frío:
$$Q_h=\dot m_h C_p(T_{h,in}-T_{h,out}),\quad Q_c=\dot m_c C_p(T_{c,out}-T_{c,in})$$
$$\Delta T_{lm}=\frac{\Delta T_1-\Delta T_2}{\ln(\Delta T_1/\Delta T_2)},\quad U=\frac{Q}{A\Delta T_{lm}},\quad R_f=\frac1U-\frac1{U_{clean}}$$
$Q$ en W, $U$ en W/(m² K) y $R_f$ en m² K/W. Si $R_f$ aumenta, U y Q decrecen a caudales y temperaturas fijas. Para generar datos se usa efectividad-NTU contracorriente, con límite de capacidades iguales. El cociente de temperaturas del logaritmo y NTU son adimensionales.

Ejecuta todas las celdas en Colab; no requiere archivos externos. Los resultados de ejemplo vienen ejecutados. """)
source=(ROOT/'src'/'thermal_ai.py').read_text().split("if __name__=='__main__':")[0]
code(source)
md("""## 2. Generación de datos y validación física
Se generan errores de sensor y fallas puntuales. El filtro exige cierre térmico relativo ≤5%, calor positivo y ambos acercamientos terminales positivos. No se entrena con verdad sintética ni bandera de fallo. Los datos son diarios y están ordenados por campaña. El target es Rf observado catorce días después; la verdad se usa únicamente para evaluación secundaria.""")
code("""raw=generate()
df=diagnose(raw)
print(df[['campaign','age_day','m_hot','m_cold','th_in','th_out','u_obs','rf_obs','valid']].head().to_string(index=False))
print('Valid rows:',int(df.valid.sum()),'/',len(df))
q,th,tc,eps=exchanger(8,10,90,24,700)
assert np.isclose(q,8*CP*(90-th))
assert np.isclose(q,10*CP*(tc-24))
assert np.isclose(q,700*AREA*lmtd(90-tc,th-24))
assert 0<eps<1 and th>24 and tc<90
assert exchanger(8,10,90,24,500)[0]<q
print(f'Clean reference Q = {q/1000:.2f} kW; energy and LMTD checks passed.')""")
md("""## 3. Forecasting / model comparison
Persistence, causal trend, tree-based regression and hybrid correction. The hybrid predicts the residual relative to an extrapolated physically diagnosed resistance. It is a physics-informed state estimate, not a neural network solving the governing PDE. All features are available at t. Entire campaigns are held out: 20 train, 5 validation, 5 test. The validation set selects the model and estimates the 90th-percentile absolute error. Test coverage is descriptive, not a guarantee.""")
code("""metrics,te,info=fit_models(df)
print(metrics.round(4).to_string(index=False))
print(json.dumps(info,indent=2))
assert set(te.campaign)==set(range(25,30))
assert np.all((te.Hybrid>=0)&(te.Hybrid<=R_MAX))""")
code("""import matplotlib.pyplot as plt
p=te[te.campaign==25]
plt.figure(figsize=(10,4))
plt.plot(p.age_day,p.target_rf_14d*1e6,label='Observed at t+14')
plt.plot(p.age_day,p.Hybrid*1e6,label='Hybrid at t+14')
plt.fill_between(p.age_day,p.pred_lo*1e6,p.pred_hi*1e6,alpha=.15,label='Empirical interval')
plt.xlabel('Forecast origin (day)');plt.ylabel('Rf (10^-6 m² K/W)');plt.legend();plt.grid(alpha=.2);plt.tight_layout()
plt.show()""",True)
md(r"""## 4. Economic optimization / optimización de limpieza
En un horizonte de 90 días se comparan limpiar una vez en día 0–89 o no limpiar. Después del día de limpieza Rf retorna a 0.00004 m² K/W y crece a la tasa pronosticada. Caudales y temperaturas se mantienen constantes. El calor no recuperado se reemplaza mediante suministro térmico adicional. Costo de energía por día:
$$C_d=\frac{Q_{clean}-Q_d}{1000}h_d\,c_{th}$$
W / 1000 = kW, multiplicar por h/día y COP/kWh-th produce COP/día. El día en parada solo se cobra limpieza + oportunidad (incluye pérdida de recuperación), evitando doble contabilización. No se modelan múltiples limpiezas, caída de presión ni restricciones reales; revisar con mantenimiento e ingeniería antes de usar en planta.""")
code("""sample=te[(te.campaign==25)&(te.age_day>=75)].iloc[0]
rate=max(0,(sample[info['selected_model']]-sample.rf_obs)/HORIZON)
args=dict(mh=sample.m_hot,mc=sample.m_cold,thi=sample.th_in,tci=sample.tc_in)
# Editable scenario inputs:
tariff=180; clean_cost=2500000; downtime_cost=2000000
plan=cleaning_plan(sample.rf_obs,rate,**args,tariff=tariff,clean_cost=clean_cost,downtime_cost=downtime_cost)
opt=plan.loc[plan.cost_cop.idxmin()]
print(f"Scenario: Rf today = {sample.rf_obs:.6f}; 14-day forecast = {sample[info['selected_model']]:.6f}")
print(f"Optimal day: {int(opt.clean_day)} (90 means no cleaning)")
print(f"Cost with optimal action: {opt.cost_cop:,.0f} COP")
print(f"No cleaning: {plan.iloc[-1].cost_cop:,.0f} COP")
print(f"Modeled difference: {plan.iloc[-1].cost_cop-opt.cost_cop:,.0f} COP")
plt.figure(figsize=(9,4));plt.plot(plan.clean_day,plan.cost_cop/1e6);plt.scatter(opt.clean_day,opt.cost_cop/1e6,color='red')
plt.xlabel('Cleaning day (90 = no cleaning)');plt.ylabel('Cost (M COP)');plt.grid(alpha=.3);plt.tight_layout();plt.show()""",True)
md("""## 5. Sensitivity analysis
The empirical 14-day forecast error band implies a plausible range of average growth rates. Compare the optimal action under each rate and energy tariff. These are separate deterministic scenarios, not probabilities. A robust decision requires real costs, operating constraints and independent field validation.""")
code("""rows=[]
for label,r in [('low',max(0,(sample.pred_lo-sample.rf_obs)/14)),('base',rate),('high',max(0,(sample.pred_hi-sample.rf_obs)/14))]:
    for t in [90,180,270]:
        x=cleaning_plan(sample.rf_obs,r,**args,tariff=t)
        y=x.loc[x.cost_cop.idxmin()]
        rows.append([label,t,r,int(y.clean_day),round(x.iloc[-1].cost_cop-y.cost_cop)])
print(pd.DataFrame(rows,columns=['growth','COP/kWh-th','Rf/day','clean day (90=none)','modeled savings COP']).to_string(index=False))""")
md("""## 6. Industrial pilot / próximos pasos
Obtain historical inlet/outlet temperature, flows, pressure drop, geometry, heat service tariff and cleaning log. Calibrate the clean reference from stable clean operation. Establish instrument uncertainty, check closure, account for variable Cp/heat loss and hydraulic constraints. Validate across future campaigns and equipment. Run recommendations in advisory-only shadow mode with human approval. Do not interpret the synthetic performance as guaranteed plant performance.

Industry inspiration: [Hexxcell](https://www.hexxcell.com/) and [AspenTech hybrid models](https://www.aspentech.com/en/solutions/aspen-hybrid-models). This is independent work.
""")
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells):c['id']=f'cell-{i:02d}'
(ROOT/'Thermal_AI_01.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
print('Notebook cells: ',len(cells))
