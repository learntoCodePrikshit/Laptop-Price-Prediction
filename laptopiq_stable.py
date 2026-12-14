import streamlit as st
from html import escape
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title='LaptopIQ 2.0 | Build Studio', page_icon='💻', layout='wide')
BASE = Path(__file__).resolve().parent
# Set these to the exact artifacts used during training.
MODEL_FILE = 'laptop_price_model.pkl'
USE_SCALER = False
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

body {background:linear-gradient(125deg,#e0edff,#f8fafc 48%,#e8e0ff)!important;}

[data-testid="stAppViewContainer"]::before {display:none;}

[data-testid="stHeader"] {background:#f8fafcbb!important;}
[data-testid="stSidebar"] {background:#eff4ffc9!important;}
[data-testid="stSidebar"] > div:first-child {background:transparent!important;}
.stTabs [data-baseweb="tab"] p {color:#172554!important;}
.stTabs [aria-selected="true"] p {color:#4338ca!important;}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><p>✦ MACHINE LEARNING / SMART SHOPPING</p><h1>💻 LaptopIQ 2.0</h1><p>BUILD STUDIO · Configure, experiment, compare and discover.</p></div>',unsafe_allow_html=True)

# CSS-only background: no scripts, iframes or page DOM modifications.
with st.sidebar:
    st.header('Background animation')
    animation = st.toggle('Animate full-screen background', value=True)
    speed = st.slider('Animation speed', 0.3, 3.0, 1.0, 0.1)
    st.caption('Floating particles and gradients across the screen. Cursor tracking is disabled for stability.')


background_css = '<style>\n.stApp {background: radial-gradient(ellipse at 12% 15%, #dbeafe 0, transparent 50%),radial-gradient(ellipse at 85% 80%,#ddd6fe 0,transparent 50%),#f8fafc!important;}\n.stApp::before {content:"";position:fixed;top:0;left:0;width:4px;height:4px;border-radius:50%;background:#6366f180;box-shadow:81vw 14vh 0 0px #0891b270, 31vw 28vh 0 0px #6366f175, 86vw 94vh 0 2px #6366f175, 75vw 54vh 0 0px #6366f175, 11vw 27vh 0 0px #6366f175, 71vw 25vh 0 2px #a855f775, 28vw 57vh 0 2px #0891b270, 0vw 97vh 0 0px #a855f775, 43vw 35vh 0 0px #2563eb65, 97vw 43vh 0 0px #6366f175, 48vw 12vh 0 1px #0891b270, 77vw 33vh 0 0px #a855f775, 68vw 15vh 0 1px #6366f175, 70vw 37vh 0 2px #0891b270, 73vw 24vh 0 2px #6366f175, 5vw 84vh 0 0px #0891b270, 10vw 29vh 0 0px #a855f775, 35vw 58vh 0 2px #0891b270, 20vw 47vh 0 1px #2563eb65, 85vw 34vh 0 2px #6366f175, 77vw 81vh 0 0px #2563eb65, 20vw 59vh 0 1px #0891b270, 81vw 88vh 0 2px #2563eb65, 87vw 41vh 0 0px #2563eb65, 4vw 40vh 0 1px #0891b270, 8vw 27vh 0 2px #0891b270, 27vw 83vh 0 1px #a855f775, 82vw 58vh 0 0px #0891b270, 17vw 31vh 0 2px #0891b270, 95vw 74vh 0 1px #a855f775, 46vw 28vh 0 0px #a855f775, 11vw 96vh 0 0px #6366f175, 19vw 80vh 0 0px #a855f775, 76vw 8vh 0 1px #a855f775, 76vw 59vh 0 2px #0891b270, 70vw 1vh 0 2px #6366f175, 87vw 68vh 0 1px #0891b270, 14vw 37vh 0 1px #2563eb65, 58vw 0vh 0 2px #0891b270, 64vw 97vh 0 0px #6366f175, 80vw 38vh 0 2px #2563eb65, 19vw 47vh 0 0px #6366f175, 76vw 41vh 0 1px #6366f175, 14vw 46vh 0 1px #2563eb65, 7vw 30vh 0 2px #6366f175, 10vw 93vh 0 1px #6366f175, 97vw 68vh 0 0px #2563eb65, 84vw 60vh 0 2px #2563eb65, 33vw 67vh 0 2px #a855f775, 27vw 69vh 0 2px #2563eb65, 91vw 39vh 0 1px #0891b270, 56vw 66vh 0 1px #6366f175, 31vw 28vh 0 0px #0891b270, 2vw 75vh 0 2px #2563eb65, 75vw 28vh 0 0px #6366f175, 90vw 80vh 0 0px #2563eb65, 8vw 4vh 0 1px #6366f175, 65vw 30vh 0 1px #a855f775, 27vw 69vh 0 0px #a855f775, 31vw 100vh 0 1px #a855f775, 24vw 12vh 0 0px #a855f775, 45vw 54vh 0 1px #a855f775, 93vw 6vh 0 2px #6366f175, 7vw 51vh 0 2px #0891b270, 13vw 31vh 0 0px #2563eb65, 68vw 57vh 0 0px #a855f775, 23vw 35vh 0 1px #2563eb65, 9vw 56vh 0 2px #6366f175, 6vw 83vh 0 2px #6366f175, 11vw 96vh 0 0px #2563eb65, 52vw 62vh 0 1px #2563eb65, 51vw 7vh 0 0px #a855f775, 0vw 49vh 0 1px #a855f775, 36vw 54vh 0 2px #a855f775, 19vw 24vh 0 1px #2563eb65;pointer-events:none;z-index:0;animation:iqFloat DURATIONs ease-in-out infinite alternate;}\n@keyframes iqFloat {from{transform:translate(-12px,-18px)}to{transform:translate(25px,30px)}}\n[data-testid="stMain"], [data-testid="stAppViewContainer"] {background:transparent!important;}\n[data-testid="stMainBlockContainer"] {position:relative;}\n[data-testid="stSidebar"] {background:#eef2fff0!important;}\n[data-testid="stHeader"] {background:#f8fafcbb!important;}\n.stTabs [data-baseweb="tab"] {color:#172554!important;}\n.iq-stage {height:245px;display:grid;place-items:center;perspective:700px;background:#eef2ff;border-radius:18px;}\n.iq-machine {width:78%;max-width:330px;transition:transform .3s;}\n.iq-stage:hover .iq-machine {transform:rotateY(12deg) rotateX(5deg) scale(1.03);}\n.iq-screen {height:145px;border:9px solid #1e293b;border-radius:13px 13px 4px 4px;background:linear-gradient(130deg,#172554,#4338ca,#0891b2);background-size:250% 250%;animation:driftColor 5s infinite alternate;display:grid;place-content:center;text-align:center;color:white;box-shadow:0 12px 30px #4338ca55;}\n.iq-screen strong {font-size:23px;color:white;}.iq-screen small {font-size:12px;margin-top:7px;color:white;}\n.iq-base {height:19px;background:linear-gradient(#cbd5e1,#64748b);border-radius:2px 2px 45% 45%;transform:scaleX(1.13);}\n@media(prefers-reduced-motion:reduce){.stApp::before,.iq-screen{animation:none!important;}}\n</style>'
background_css = background_css.replace("DURATION", str(round(12 / speed, 2)))
if not animation:
    background_css = background_css.replace("animation:iqFloat", "animation:none; --unused:iqFloat")
st.markdown(background_css, unsafe_allow_html=True)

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
    if not st.session_state.get("verified_training", MAPPINGS_VERIFIED):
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
    st.checkbox('I verified the training encodings and feature order', value=MAPPINGS_VERIFIED, key='verified_training', help='Compare every mapping in this Python file with your notebook before checking.')
    candidates = sorted(p.name for p in BASE.glob('laptop_price_model*.pkl'))
    options = candidates or [MODEL_FILE]
    model_name = st.selectbox('Trained model', options, index=options.index(MODEL_FILE) if MODEL_FILE in options else 0)
    scaled = st.toggle('Apply saved scaler', value=USE_SCALER, help='Must match the selected model’s training preprocessing.')
    st.caption('Model output is assumed to be in INR. Load only trusted model files.')
    with st.expander('Model diagnostics', expanded=True):
        try:
            engine, preprocessing = load_artifacts(model_name, scaled)
            st.success('Model and selected preprocessing loaded')
            st.write('Model:', type(engine).__name__)
            first = preprocessing if preprocessing is not None else engine
            st.write('Expected features:', getattr(first, 'n_features_in_', 'Unknown'))
            st.write('Input names:', list(getattr(first, 'feature_names_in_', [])) or 'Not stored; check notebook order')
            st.write('Interface features:', list(MAPPINGS))
            if getattr(first, 'n_features_in_', len(MAPPINGS)) != len(MAPPINGS):
                st.error('Feature count mismatch: update the interface using your notebook.')
        except Exception as exc:
            st.error(f'Artifact loading failed: {exc}')
            if scaled and not (BASE / SCALER_FILE).exists():
                st.info('The scaler.pkl file is missing. Restore your original training scaler. Disable scaling only if the model was trained without it.')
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
            feedback = st.empty()
    with right:
        with st.container(border=True):
            st.subheader('02 / Live laptop profile')
            # Animated laptop with pointer-controlled tilt; labels are escaped.
            cpu_label=escape(values['processor']); gpu_label=escape(values['gpu']); ram_label=escape(values['ram'])
            st.markdown(f'''<div class="iq-stage"><div class="iq-machine"><div class="iq-screen"><strong>{cpu_label}</strong><small>{ram_label} RAM · {gpu_label}</small><small>✦ LaptopIQ</small></div><div class="iq-base"></div></div></div>''', unsafe_allow_html=True)
            st.caption('Hover over the laptop for a 3D-style tilt effect.')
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
    signature=(tuple(values.values()),model_name,scaled,st.session_state.get("verified_training",False))
    if predict:
        st.session_state.result=None
        if not st.session_state.get("verified_training", MAPPINGS_VERIFIED):
            feedback.warning('Verify the categorical mappings and feature order in this Python file, then tick the verification checkbox in the sidebar.')
        else:
            try:
                with st.spinner('Analyzing your configuration…'):
                    price=estimate(values,model_name,scaled)
                st.session_state.result=(signature,price)
                st.session_state.history.append({**values,'Model':model_name,'Scaled':scaled,'Estimated price (INR)':round(price,2)})
                st.balloons()
            except Exception as exc: feedback.error(f'Prediction failed: {exc}')
    if st.session_state.result and st.session_state.result[0]==signature:
        price=st.session_state.result[1]
        feedback.success(f'Estimated price: ₹{price:,.2f}')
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
