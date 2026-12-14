import streamlit as st
import streamlit.components.v1 as components
import json
from html import escape
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title='LaptopIQ 2.0 | Build Studio', page_icon='💻', layout='wide')
BASE = Path(__file__).resolve().parent
# Set these to the exact artifacts used during training.
MODEL_FILE = 'laptop_price_model.pkl'
USE_SCALER = True
SCALER_FILE = 'scaler.pkl'
# The first four mappings are from your earlier configuration.
# VERIFY the last three mappings against your training notebook before predicting.
MAPPINGS = {
    'processor': {'AMD Ryzen 3':0,'AMD Ryzen 5':1,'AMD Ryzen 7':2,'AMD Ryzen 9':3,'Intel i3':4,'Intel i5':5,'Intel i7':6,'Intel i9':7},
    'ram': {'4 GB':0,'8 GB':1,'16 GB':2,'32 GB':3,'64 GB':4},
    'storage': {'1TB HDD':0,'1TB SSD':1,'256GB SSD':2,'2TB SSD':3,'512GB SSD':4},
    'gpu': {'AMD Radeon RX 6600':0,'AMD Radeon RX 6800':1,'Integrated':2,'Nvidia GTX 1650':3,'Nvidia RTX 2060':4,'Nvidia RTX 3060':5,'Nvidia RTX 3080':6},
    'screen': {'13.3 inches':0,'14 inches':1,'15.6 inches':2,'17.3 inches':3},
    'resolution': {'1920x1080':0,'2560x1440':1,'3840x2160':2},
    'operating_system': {'Linux':0,'macOS':1,'Windows':2},
}
MAPPINGS_VERIFIED = False # Set True after verifying ALL mappings and feature names/order.

st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 12% 15%, #dbeafe 0, transparent 40%), radial-gradient(ellipse at 90% 75%, #ddd6fe 0, transparent 45%), #f8fafc; color:#172554;}
[data-testid="stAppViewContainer"]::before {content:""; position:fixed; inset:-30%; pointer-events:none; background: radial-gradient(circle at 20% 30%, #60a5fa33 0, transparent 18%),radial-gradient(circle at 75% 65%,#a78bfa44 0,transparent 20%); animation: drift 14s ease-in-out infinite alternate;}
@keyframes drift {from{transform:translate(-5%, -3%) rotate(-8deg)} to{transform:translate(7%,5%) rotate(8deg)}}
@keyframes rise {from{opacity:0;transform:translateY(14px)} to{opacity:1;transform:translateY(0)}}
.hero {padding:2.2rem; border-radius:26px; background:linear-gradient(125deg,#172554,#4338ca,#2563eb); color:white; margin-bottom:1.4rem; box-shadow:0 16px 40px #3730a330; animation:rise .7s ease-out;}
.hero h1 {color:white; font-size:clamp(2rem,5vw,3.6rem); margin:0;}.hero p{color:#dbeafe; margin:0;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"] {background:#ffffffc9; border-radius:20px; backdrop-filter:blur(12px);}
[data-testid="stMetric"] {padding:16px; border:1px solid #dbeafe;}
.stButton button {border:0; border-radius:14px; background:linear-gradient(100deg,#2563eb,#7c3aed); color:white; font-weight:700; min-height:3rem; transition:transform .2s,box-shadow .2s;}
[data-testid="stMetric"] {transition:transform .25s,box-shadow .25s;} [data-testid="stMetric"]:hover {transform:translateY(-5px);box-shadow:0 12px 30px #6366f125;} .stButton button:hover {transform:translateY(-3px);box-shadow:0 8px 24px #6366f155;color:white;}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:#ffffffa6;padding:6px;border-radius:18px;flex-wrap:wrap}.stTabs [data-baseweb="tab"]{border-radius:12px;padding:12px 16px;transition:background .2s}.stTabs [aria-selected="true"]{background:#e0e7ff;color:#3730a3}.stTabs [data-baseweb="tab"]:hover{background:#dbeafe}.stApp [data-testid="stMainBlockContainer"]{max-width:1450px}.stDownloadButton button{border-radius:12px}.stSlider [role="slider"]{box-shadow:0 0 0 5px #6366f122} .hero{background-size:200% 200%;animation:rise .7s ease-out,driftColor 12s ease infinite alternate}@keyframes driftColor{to{background-position:100% 100%}}
@media(prefers-reduced-motion:reduce){*,*::before{animation:none!important;transition:none!important;}}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><p>✦ MACHINE LEARNING / SMART SHOPPING</p><h1>💻 LaptopIQ 2.0</h1><p>BUILD STUDIO · Configure, experiment, compare and discover.</p></div>',unsafe_allow_html=True)

# Interactive canvas: pointer tracking is local to this large embedded panel.
components.html(r"""
<!doctype html><html><head><style>
html,body{margin:0;width:100%;height:100%;overflow:hidden;font-family:system-ui;background:transparent}
#stage{position:relative;width:100%;height:100%;overflow:hidden;border-radius:22px;background:radial-gradient(ellipse at 25% 20%,#e0f2fe,#eef2ff 55%,#ddd6fe);touch-action:pan-y}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.copy{position:absolute;top:22px;left:24px;pointer-events:none;color:#172554;text-shadow:0 1px 5px white}.copy b{font-size:25px}.copy small{display:block;margin-top:6px;color:#334155}
.controls{position:absolute;bottom:14px;left:20px;display:flex;gap:8px;flex-wrap:wrap}button{background:#fff;border:1px solid #a5b4fc;border-radius:20px;padding:8px 14px;color:#3730a3;cursor:pointer;font-weight:600}button:hover{background:#e0e7ff}#status{position:absolute;bottom:20px;right:18px;color:#4338ca;font-size:12px;pointer-events:none}
</style></head><body><div id="stage"><canvas id="particles"></canvas><div class="copy"><b>Explore your next machine ✦</b><small>Move your mouse here to repel particles. Click to create a burst.</small></div><div class="controls"><button id="mode">Mode: Repel</button><button id="pause">Pause</button><button id="reset">Reset</button><label style="color:#3730a3;background:white;border-radius:20px;padding:7px 10px">Speed <input id="speed" type="range" min="0.3" max="3" step="0.1" value="1" style="width:65px"></label><button id="theme">Neon</button></div><span id="status">Interactive network</span></div>
<script>
(()=>{
const stage=document.getElementById('stage'),canvas=document.getElementById('particles'),ctx=canvas.getContext('2d');
if(!ctx){document.getElementById('status').textContent='Canvas unavailable';return;}
let w=1,h=1,points=[],mouse=null,mode=0,paused=matchMedia('(prefers-reduced-motion: reduce)').matches,raf=0,last=0;
const modes=['Repel','Attract','Connect'],colors=['#2563eb','#7c3aed','#0891b2'];
function seed(){points=Array.from({length:Math.max(35,Math.min(115,Math.round(w*h/3400)))},(_,i)=>({x:Math.random()*w,y:Math.random()*h,vx:(Math.random()-.5)*1.7,vy:(Math.random()-.5)*1.7,r:2+Math.random()*2.2,color:colors[i%3]}));}
function resize(){const rect=stage.getBoundingClientRect();w=Math.max(1,rect.width);h=Math.max(1,rect.height);const dpr=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);seed();if(paused)draw(0);}
function locate(e){const r=canvas.getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top};}
stage.addEventListener('pointermove',e=>{mouse=locate(e);if(paused)draw(0);});stage.addEventListener('pointerleave',()=>{mouse=null;if(paused)draw(0);});stage.addEventListener('pointercancel',()=>{mouse=null;});
canvas.addEventListener('pointerdown',e=>{mouse=locate(e);for(const p of points){let dx=p.x-mouse.x,dy=p.y-mouse.y,d=Math.hypot(dx,dy)||1;if(d<220){p.vx+=dx/d*9*(1-d/220);p.vy+=dy/d*9*(1-d/220);}}});
function draw(dt){ctx.clearRect(0,0,w,h);for(const p of points){if(dt){if(mouse&&mode!==2){let dx=p.x-mouse.x,dy=p.y-mouse.y,d=Math.hypot(dx,dy)||1;if(d<155){let f=(1-d/155)*.9*(mode===0?1:-1);p.vx+=dx/d*f*dt;p.vy+=dy/d*f*dt;}}p.vx*=Math.pow(.985,dt);p.vy*=Math.pow(.985,dt);let speed=Math.hypot(p.vx,p.vy);if(speed>7){p.vx*=7/speed;p.vy*=7/speed;}if(speed<.35){p.vx+=.12*(Math.random()-.5);p.vy+=.12*(Math.random()-.5);}p.x=(p.x+p.vx*dt+w)%w;p.y=(p.y+p.vy*dt+h)%h;}}
for(let i=0;i<points.length;i++){const p=points[i];for(let j=i+1;j<points.length;j++){const q=points[j],d=Math.hypot(p.x-q.x,p.y-q.y);if(d<125){ctx.strokeStyle=`rgba(79,70,229,${.65*(1-d/125)})`;ctx.lineWidth=1.25;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();}}ctx.fillStyle=p.color;ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,Math.PI*2);ctx.fill();if(mouse&&Math.hypot(p.x-mouse.x,p.y-mouse.y)<155){ctx.strokeStyle='rgba(37,99,235,.25)';ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(mouse.x,mouse.y);ctx.stroke();}}
if(mouse){ctx.strokeStyle='rgba(79,70,229,.35)';ctx.setLineDash([5,7]);ctx.beginPath();ctx.arc(mouse.x,mouse.y,mode===2?65:155,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);}}
function tick(t){if(paused)return;const dt=last?Math.min(2,(t-last)/16.67):1;last=t;draw(dt*Number(document.getElementById("speed").value));raf=requestAnimationFrame(tick);}
function start(){cancelAnimationFrame(raf);last=0;if(!paused)raf=requestAnimationFrame(tick);else draw(0);document.getElementById('pause').textContent=paused?'Play':'Pause';document.getElementById('status').textContent=paused?'Paused':'Interactive network • Live';}
document.getElementById('mode').onclick=()=>{mode=(mode+1)%3;document.getElementById('mode').textContent='Mode: '+modes[mode];if(paused)draw(0);};document.getElementById('pause').onclick=()=>{paused=!paused;start();};document.getElementById('reset').onclick=()=>{seed();draw(0);};
document.getElementById('theme').onclick=()=>{const dark=stage.dataset.dark!=='yes';stage.dataset.dark=dark?'yes':'no';stage.style.background=dark?'radial-gradient(ellipse at center,#312e81,#0f172a)':'';document.querySelector('.copy').style.color=dark?'white':'';document.querySelector('.copy').style.textShadow=dark?'none':'';document.querySelector('.copy small').style.color=dark?'#c7d2fe':'';colors.splice(0,3,...(dark?['#60a5fa','#c084fc','#22d3ee']:['#2563eb','#7c3aed','#0891b2']));seed();draw(0);};resize();if(window.ResizeObserver)new ResizeObserver(resize).observe(stage);else addEventListener('resize',resize);start();
})();
</script></body></html>
""", height=340, scrolling=False)

PRESETS = {
    'Student': {'processor':'Intel i3','ram':'8 GB','storage':'256GB SSD','gpu':'Integrated'},
    'Developer': {'processor':'Intel i7','ram':'16 GB','storage':'512GB SSD','gpu':'Integrated'},
    'Gaming': {'processor':'AMD Ryzen 7','ram':'32 GB','storage':'1TB SSD','gpu':'Nvidia RTX 3060'},
    'Workstation': {'processor':'Intel i9','ram':'64 GB','storage':'2TB SSD','gpu':'Nvidia RTX 3080'},
}
def apply_preset(name):
    for key,value in PRESETS[name].items():
        if value in MAPPINGS[key]: st.session_state[key]=value

@st.cache_resource
def load_artifacts(model_name, scaled):
    model = joblib.load(BASE / model_name)
    scaler = joblib.load(BASE / SCALER_FILE) if scaled else None
    return model, scaler


def estimate(values, model_name, scaled):
    if not MAPPINGS_VERIFIED:
        raise ValueError("Verify training mappings before predicting.")
    model,scaler=load_artifacts(model_name,scaled)
    row=pd.DataFrame([{k:MAPPINGS[k][v] for k,v in values.items()}],columns=list(MAPPINGS))
    first=scaler if scaler is not None else model
    if hasattr(first,'feature_names_in_'):
        names=list(first.feature_names_in_)
        if set(names)!=set(row.columns): raise ValueError(f'Training feature names: {names}. Update MAPPINGS keys to match.')
        row=row[names]
    if hasattr(first,'n_features_in_') and first.n_features_in_!=row.shape[1]: raise ValueError('Feature count does not match training.')
    X=scaler.transform(row if hasattr(scaler,'feature_names_in_') else row.to_numpy()) if scaler is not None else row if hasattr(model,'feature_names_in_') else row.to_numpy()
    if scaler is not None and hasattr(model,'feature_names_in_'): X=pd.DataFrame(X,columns=model.feature_names_in_)
    price=float(model.predict(X)[0])
    if not np.isfinite(price) or price<0: raise ValueError('Model returned an invalid price.')
    return price

if 'history' not in st.session_state: st.session_state.history = []
if 'result' not in st.session_state: st.session_state.result = None
with st.sidebar:
    st.header('⚙️ Prediction engine')
    candidates = sorted(p.name for p in BASE.glob('laptop_price_model*.pkl'))
    options = candidates or [MODEL_FILE]
    model_name = st.selectbox('Trained model', options, index=options.index(MODEL_FILE) if MODEL_FILE in options else 0)
    scaled = st.toggle('Apply saved scaler', value=USE_SCALER, help='Must match the selected model’s training preprocessing.')
    st.caption('Model output is assumed to be in INR. Load only trusted model files.')
    st.divider()
    if st.button('Clear prediction history', use_container_width=True):
        st.session_state.history = []
        st.session_state.result = None

build, compare, lab, history = st.tabs(['🛠 Configure laptop','⚡ Compare builds','🧪 Upgrade lab','📊 Prediction history'])
with build:
    st.caption('QUICK BUILD · Choose a preset or customize every component below.')
    for col,(name,emoji) in zip(st.columns(4), [('Student','📚'),('Developer','💻'),('Gaming','🎮'),('Workstation','🚀')]):
        col.button(f'{emoji} {name}', on_click=apply_preset,args=(name,),use_container_width=True)
    left,right = st.columns([1.25,1],gap='large')
    with left:
        with st.container(border=True):
            st.subheader('01 / Hardware configuration')
            a,b=st.columns(2)
            values={}
            for i,(feature,mapping) in enumerate(MAPPINGS.items()):
                with (a if i%2==0 else b):
                    values[feature]=st.selectbox(feature.replace('_',' ').title(),list(mapping),key=feature)
            budget=st.slider('Your budget (₹)',20000,500000,100000,step=5000,format='₹%d')
            st.caption('Change any specification to update the live preview immediately.')
            predict=st.button('✦ Predict laptop price',type='primary',use_container_width=True)
    with right:
        with st.container(border=True):
            st.subheader('02 / Live laptop profile')
            # Animated laptop with pointer-controlled tilt; labels are escaped.
            cpu_label=escape(values['processor']); gpu_label=escape(values['gpu']); ram_label=escape(values['ram'])
            components.html(f"""<style>body{{margin:0;font-family:system-ui;background:#eef2ff;border-radius:18px;overflow:hidden}}.stage{{height:245px;display:grid;place-items:center;perspective:700px}}.machine{{width:78%;max-width:330px;transition:transform .12s;transform-style:preserve-3d}}.screen{{height:145px;border:9px solid #1e293b;border-radius:13px 13px 4px 4px;background:linear-gradient(130deg,#172554,#4338ca,#0891b2);background-size:250% 250%;animation:glow 5s infinite alternate;display:grid;place-content:center;text-align:center;color:white;box-shadow:0 12px 30px #4338ca55}}.screen strong{{font-size:23px}}.screen small{{font-size:12px;margin-top:7px}}.base{{height:19px;background:linear-gradient(#cbd5e1,#64748b);border-radius:2px 2px 45% 45%;transform:scaleX(1.13)}}@keyframes glow{{to{{background-position:100% 100%}}}}@media(prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}</style><div class="stage"><div class="machine"><div class="screen"><strong>{cpu_label}</strong><small>{ram_label} RAM · {gpu_label}</small><small>✦ LaptopIQ</small></div><div class="base"></div></div></div><script>const stage=document.querySelector('.stage'),m=document.querySelector('.machine');stage.onpointermove=e=>{{if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;let r=stage.getBoundingClientRect();m.style.transform=`rotateY(${{(e.clientX/r.width-.5)*32}}deg) rotateX(${{(.5-e.clientY/r.height)*24}}deg)`}};stage.onpointerleave=()=>m.style.transform='';</script>""",height=245)
            st.caption('Move your mouse over the laptop to rotate it.')
            st.caption(values['processor']+' • '+values['gpu'])
            ram=int(values['ram'].split()[0])
            storage=values['storage']
            capacity=2048 if storage.startswith('2TB') else 1024 if storage.startswith('1TB') else int(storage.split('GB')[0])
            c,d=st.columns(2)
            c.metric('Memory',values['ram']); d.metric('Storage',storage)
            st.write('Memory capacity / 64 GB');st.progress(ram/64)
            st.write('Storage capacity / 2 TB');st.progress(capacity/2048)
            st.caption('Configuration-based indicator (not a benchmark)')
            score= min(100,round(25*ram/64+45*(values['gpu']!='Integrated')+30*capacity/2048))
            st.progress(score/100,text=f'Hardware capacity indicator: {score}/100')
            st.write('🖥️ '+values['screen']+' · '+values['resolution'])
    signature=(tuple(values.values()),model_name,scaled)
    if predict:
        st.session_state.result=None
        if not MAPPINGS_VERIFIED:
            st.warning('Verify the categorical mappings and feature order in laptopiq2_studio.py, then set MAPPINGS_VERIFIED = True.')
        else:
            try:
                with st.spinner('Analyzing your configuration…'):
                    price=estimate(values,model_name,scaled)
                st.session_state.result=(signature,price)
                st.session_state.history.append({**values,'Model':model_name,'Scaled':scaled,'Estimated price (INR)':round(price,2)})
                st.balloons()
            except Exception as exc: st.error(f'Prediction failed: {exc}')
    if st.session_state.result and st.session_state.result[0]==signature:
        price=st.session_state.result[1]
        with st.container(border=True):
            st.subheader('03 / Your AI price estimate')
            x,y,z=st.columns(3)
            x.metric('Estimated price',f'₹{price:,.2f}')
            y.metric('Your budget',f'₹{budget:,}')
            z.metric('Budget remaining',f'₹{budget-price:,.2f}')
            if price<=budget: st.success('Your configuration is within budget.')
            else: st.warning('Your configuration exceeds your budget.')
            st.caption('ML estimate, not a live retailer quotation.')
with compare:
    st.subheader('Compare your saved predictions')
    if len(st.session_state.history)<2:
        st.info('Predict at least two configurations to unlock the comparison dashboard.')
    else:
        records=st.session_state.history
        labels=[f"Build {i+1} · {r['processor']} · {r['ram']}" for i,r in enumerate(records)]
        ca,cb=st.columns(2)
        ia=ca.selectbox('First build',range(len(records)),format_func=lambda i:labels[i])
        ib=cb.selectbox('Second build',range(len(records)),index=len(records)-1,format_func=lambda i:labels[i])
        ra,rb=records[ia],records[ib]
        pa,pb=ra['Estimated price (INR)'],rb['Estimated price (INR)']
        ca.metric('First estimate',f'₹{pa:,.2f}')
        cb.metric('Second estimate',f'₹{pb:,.2f}',delta=f'₹{pb-pa:,.2f}',delta_color='inverse')
        st.bar_chart(pd.DataFrame({'Build':['First','Second'],'Price (INR)':[pa,pb]}).set_index('Build'))
        st.dataframe(pd.DataFrame({'Specification':list(MAPPINGS),'First':[ra[k] for k in MAPPINGS],'Second':[rb[k] for k in MAPPINGS]}),hide_index=True,use_container_width=True)
        st.caption('Estimates may use different prediction engines or preprocessing settings.')
with lab:
    st.subheader('Upgrade simulator')
    st.caption('Explore how changing a single hardware component affects the model estimate. Your current build stays unchanged.')
    feature=st.selectbox('Component to experiment with',list(MAPPINGS),format_func=lambda x:x.replace('_',' ').title(),key='lab_feature')
    alternatives=st.multiselect('Options to compare',list(MAPPINGS[feature]),default=list(MAPPINGS[feature]),key='lab_options_'+feature)
    lab_signature=(signature,feature,tuple(alternatives))
    if st.button('Run upgrade simulation',type='primary',key='simulate'):
        st.session_state.pop('lab_result',None)
        try:
            if not alternatives: raise ValueError('Select at least one option.')
            baseline=estimate(values,model_name,scaled)
            rows=[]
            with st.spinner('Testing hardware combinations…'):
                progress=st.progress(0)
                for i,option in enumerate(alternatives):
                    trial={**values,feature:option}
                    predicted=estimate(trial,model_name,scaled)
                    rows.append({'Option':option,'Estimated price (INR)':predicted,'Change vs current (INR)':predicted-baseline})
                    progress.progress((i+1)/len(alternatives))
            st.session_state.lab_result=(lab_signature,baseline,rows)
        except Exception as exc: st.error(str(exc))
    if st.session_state.get('lab_result') and st.session_state.lab_result[0]==lab_signature:
        _,baseline,rows=st.session_state.lab_result
        frame=pd.DataFrame(rows)
        low=frame.loc[frame['Estimated price (INR)'].idxmin()]
        x,y=st.columns(2)
        x.metric('Current build',f'₹{baseline:,.2f}')
        y.metric('Lowest estimated option',str(low['Option']),f'₹{low["Change vs current (INR)"]:,.2f}',delta_color='inverse')
        st.bar_chart(frame.set_index('Option')['Estimated price (INR)'])
        st.dataframe(frame,hide_index=True,use_container_width=True)
        st.download_button('Export simulation',frame.to_csv(index=False),'upgrade_simulation.csv','text/csv')
        st.caption('Model estimates are not guaranteed market prices. Lower price does not imply better hardware.')
    st.divider()
    st.subheader('Budget planner')
    down=st.slider('Upfront payment (%)',0,100,20,key='down')
    months=st.select_slider('Savings period (months)',options=[3,6,9,12,18,24],value=12)
    target=st.session_state.result[1] if st.session_state.result and st.session_state.result[0]==signature else float(budget)
    st.caption('Uses the current estimate if available; otherwise your selected budget. No interest or fees included.')
    a,b,c=st.columns(3)
    a.metric('Target',f'₹{target:,.0f}')
    b.metric('Upfront',f'₹{target*down/100:,.0f}')
    c.metric('Monthly savings',f'₹{target*(1-down/100)/months:,.0f}')
with history:
    if st.session_state.history:
        df=pd.DataFrame(st.session_state.history)
        a,b,c=st.columns(3)
        a.metric('Saved builds',len(df))
        b.metric('Lowest estimate',f"₹{df['Estimated price (INR)'].min():,.0f}")
        c.metric('Average estimate',f"₹{df['Estimated price (INR)'].mean():,.0f}")
        st.line_chart(df['Estimated price (INR)'])
        st.dataframe(df,use_container_width=True)
        st.download_button('Download prediction history',df.to_csv(index=False),'predictions.csv','text/csv')
    else: st.info('Your predicted configurations will appear here.')
