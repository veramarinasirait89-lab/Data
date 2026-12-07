import streamlit as st
import joblib
from pathlib import Path
from html import escape
from preprocessing import preprocess_input, education_mapping

st.set_page_config(page_title='Census Income Prediction', page_icon='📊', layout='wide')
st.markdown('''<style>
.stApp {background:#F1F4F8;color:#142438;}
.block-container {max-width:1100px;padding-top:2.5rem;}
.hero {background:#142438;color:white;padding:32px;border-radius:18px;margin-bottom:24px;}
.hero h1 {color:white;margin:8px 0;font-size:2.3rem;}
.eyebrow {color:#D6B77A;letter-spacing:3px;font-size:12px;font-weight:700;}
.kpi {background:white;border:1px solid #E1E7EF;border-top:3px solid #D6B77A;border-radius:12px;padding:20px;margin-bottom:16px;color:#142438;}
.kpi small {color:#64748B;letter-spacing:1px;}.kpi strong {display:block;font-size:28px;margin-top:8px;}
[data-testid="stForm"] {background:white;border:1px solid #E1E7EF;border-radius:16px;padding:24px;}
.stApp h2,.stApp h3,.stApp label {color:#142438;}
.stFormSubmitButton button {background:#142438;color:white;border:0;border-radius:9px;min-height:48px;}
.stFormSubmitButton button:hover {background:#28435F;color:white;}
.result {background:white;border:1px solid #E1E7EF;border-radius:16px;padding:24px;color:#142438;display:flex;align-items:center;gap:28px;flex-wrap:wrap;}
.ring {width:150px;height:150px;border-radius:50%;display:grid;place-items:center;flex-shrink:0;}
.ring-inner {background:white;width:118px;height:118px;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;}
.result small {color:#64748B;}.result h2 {margin:8px 0;}.legend {line-height:2;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / 'final_income_model.joblib')

try:
    artifact = load_model()
except Exception as exc:
    st.error('Unable to load the latest model artifact. Check the file and package versions.')
    st.stop()
model = artifact['model']
feature_columns = artifact['feature_columns']

def options(prefix):
    return [c[len(prefix)+1:] for c in feature_columns if c.startswith(prefix+'_')]

def select(label, values, default):
    return st.selectbox(label, values, index=values.index(default) if default in values else 0)

st.markdown('''<div class="hero"><div class="eyebrow">DREAM TEAM / DATA SCIENCE</div><h1>Census Income Prediction</h1><p>Machine Learning · Income Classification</p><div style="width:65px;height:3px;background:#D6B77A;margin:18px 0"></div><div>Explore annual income predictions through demographic and employment insights.</div></div>''', unsafe_allow_html=True)
for col, label, value in zip(st.columns(3), ['MODEL ALGORITHM','TEST ACCURACY','MODEL FEATURES'], [artifact['model_name'] + ' (' + artifact['strategy'] + ')', f"{artifact['metrics']['Accuracy']:.2%}",len(feature_columns)]):
    col.markdown(f'<div class="kpi"><small>{label}</small><strong>{escape(str(value))}</strong></div>', unsafe_allow_html=True)

with st.form('income_form'):
    st.subheader('Personal Information')
    c1,c2=st.columns(2)
    with c1:
        age=st.number_input('Age',17,90,35)
        education=select('Education Group',list(education_mapping),'Sarjana')
        relationship=select('Relationship Group',options('Relationship_Group'),'Not-in-family')
    with c2:
        gender=select('Gender',options('Gender'),'Female')
        marital=select('Marital Status',options('Marital Status'),'Never-married')
    st.divider()
    st.subheader('Employment Information')
    c3,c4=st.columns(2)
    with c3:
        workclass=select('Workclass',options('Workclass'),'Private')
        hours=st.number_input('Working Hours per Week',1,99,40)
    with c4:
        occupation=select('Occupation',options('Occupation'),'Prof-specialty')
    submitted=st.form_submit_button('Predict Annual Income',type='primary',use_container_width=True)

if submitted:
    input_data={'Age':age,'Hours per Week':hours,'Education':education,'Workclass':workclass,'Marital Status':marital,'Occupation':occupation,'Relationship_Group':relationship,'Gender':gender}
    try:
        processed=preprocess_input(input_data,feature_columns)
        scores=dict(zip(model.classes_,model.predict_proba(processed)[0]))
        prediction=int(scores[1] >= artifact['threshold'])
        low,high=float(scores[0])*100,float(scores[1])*100
        score=float(scores[prediction])*100
        result='&gt; $50,000' if prediction==1 else '≤ $50,000'
        st.markdown(f'''<div class="result"><div class="ring" style="background:conic-gradient(#142438 0% {low:.6f}%,#D6B77A {low:.6f}% 100%)"><div class="ring-inner"><strong style="font-size:25px">{score:.2f}%</strong><small>Predicted class score</small></div></div><div style="flex:1;min-width:220px"><small>INCOME CLASSIFICATION RESULT</small><h2>{result}</h2><div class="legend"><span style="color:#142438">●</span> Income ≤ $50K: <b>{low:.2f}%</b><br><span style="color:#A58649">●</span> Income &gt; $50K: <b>{high:.2f}%</b></div></div></div>''',unsafe_allow_html=True)
    except Exception as exc:
        st.error('Prediction failed. Please check the application logs.')
        print(f'Prediction error: {exc}')

st.caption(f"Test F1: {artifact['metrics']['F1']:.2%} · ROC-AUC: {artifact['metrics']['ROC-AUC']:.2%} · Threshold: {artifact['threshold']:.2f}")
st.divider()
st.caption('Developed by Dream Team | Data Science Final Project')
st.caption('Educational demonstration only. Model scores are not calibrated probabilities. Not intended for employment or lending decisions.')
