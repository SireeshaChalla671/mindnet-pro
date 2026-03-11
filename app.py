"""
MindNet Pro — Flask API
Real ANN ensemble (3 models) — all weights in JSON, no pickle needed.
"""
from flask import Flask, request, jsonify, render_template
import numpy as np, json, os

app = Flask(__name__)
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

# ── Activations
def leaky(Z,a=0.1):  return np.where(Z>0,Z,a*Z)
def sigmoid(Z):       return 1/(1+np.exp(-np.clip(Z,-500,500)))
def softmax(Z):
    Z=Z-Z.max(1,keepdims=True); e=np.exp(Z); return e/e.sum(1,keepdims=True)

def ann_fwd(X, W_list, b_list):
    A=X
    for i,(W,b) in enumerate(zip(W_list,b_list)):
        Z=A@np.array(W)+np.array(b)
        A=leaky(Z) if i<len(W_list)-1 else softmax(Z)
    return A

def reg_fwd(X, W_list, b_list):
    A=X
    for i,(W,b) in enumerate(zip(W_list,b_list)):
        Z=A@np.array(W)+np.array(b)
        A=leaky(Z) if i<len(W_list)-1 else sigmoid(Z)
    return A.flatten()

def ensemble_fwd(X, ens):
    return np.mean([ann_fwd(X,m['W'],m['b']) for m in ens], axis=0)

def engineer(s,st,ac,so,cg,ph,fi,jo,yr,ag,at):
    return [s,st,ac,so,cg,ph,fi,jo,yr,ag,at,
            (10-s)/10*ac/10, so/10*(1-fi/2),
            st/14*(1. if s>6 else .6),
            (s/10+ph/14+at/100)/3,
            fi/2+jo*.3+(4-cg/2.5)*.1,
            st/14*ac/10*(1-s/10)]

# ── Load model (JSON only — no pickle)
print("Loading MindNet Pro ANN ensemble...")
with open(os.path.join(MODEL_DIR,'weights.json'))    as f: md  = json.load(f)
with open(os.path.join(MODEL_DIR,'metrics.json'))    as f: mets= json.load(f)
with open(os.path.join(MODEL_DIR,'regressors.json')) as f: rj  = json.load(f)

ENSEMBLE = md.get('ensemble',[])
WEIGHTS  = md['weights']; BIASES = md['biases']
MEAN     = np.array(md['scaler_mean']); SCALE = np.array(md['scaler_scale'])
USE_ENS  = len(ENSEMBLE)>0
print(f"✅ {'Ensemble' if USE_ENS else 'Single'} ({len(ENSEMBLE)} models) | Acc={mets['accuracy']*100:.2f}% F1={mets['f1_weighted']:.4f} AUC={mets['roc_auc']:.4f}")

LABELS={0:'Low',1:'Moderate',2:'High'}; COLORS={0:'#6bffb8',1:'#ffd76b',2:'#ff6b6b'}
RAW_ORDER=['sleep_hours','study_hours','academic_stress','social_support','cgpa',
           'physical_act','financial_stress','part_time_job','year','age','attendance']

def suggestions(feat, level, dep, anx):
    s=feat.get('sleep_hours',6.5);st=feat.get('study_hours',6);ac=feat.get('academic_stress',5)
    so=feat.get('social_support',5.5);ph=feat.get('physical_act',3.5)
    fi=feat.get('financial_stress',0);jo=feat.get('part_time_job',0)
    out=[]
    if s<6:   out.append({"icon":"😴","priority":"high","title":"Critical: Increase Sleep to 7–8 Hours","body":f"You're sleeping ~{s:.0f}h. Sleep deprivation harms memory, mood and exam performance more than any other single factor.","tag":"Sleep"})
    if ac>=7:  out.append({"icon":"📋","priority":"high","title":"Break Work into 25-Min Pomodoros","body":"High academic stress. Timed blocks prevent overwhelm — each completed block releases dopamine and makes the next one easier.","tag":"Academic"})
    if so<=4:  out.append({"icon":"💬","priority":"medium","title":"Reconnect With One Person Today","body":f"Social support low ({so:.0f}/10). Isolation amplifies stress ×3. A short text or coffee with a friend is enough.","tag":"Social"})
    if ph<2:   out.append({"icon":"🚶","priority":"medium","title":"10-Min Walk, No Phone","body":"Very low physical activity. A 10-min walk raises BDNF and cuts anxiety — equivalent to a low-dose anxiolytic, free and immediate.","tag":"Physical"})
    if dep>0.6:out.append({"icon":"📓","priority":"high","title":"Brain Dump Journaling — 5 Minutes","body":"Depression risk elevated. Writing anxious thoughts uncensored for 5 min removes them from the worry loop and frees cognitive resources.","tag":"Mental"})
    if fi>=2:  out.append({"icon":"💰","priority":"medium","title":"Explore Campus Financial Aid","body":"Financial stress predicts burnout. Most campuses have emergency grants and food support that students don't know about.","tag":"Financial"})
    if st>10:  out.append({"icon":"⏱️","priority":"medium","title":"Quality Over Quantity","body":f"Studying {st:.0f}h/day is counterproductive past ~8h. 4 focused hours of active recall beat 12h of passive re-reading.","tag":"Academic"})
    if jo==1 and level>=1: out.append({"icon":"🔄","priority":"low","title":"Reduce Work Hours During Exams","body":"Part-time job + exam stress is a known burnout pattern. One fewer shift during exam month makes a measurable difference.","tag":"Work-Life"})
    if level==2: out.insert(0,{"icon":"🆘","priority":"urgent","title":"Talk to Campus Counsellor Today","body":"High stress detected. iCall: 9152987821 | Vandrevala: 1860-2662-345. Reaching out is the strongest thing you can do.","tag":"Crisis"})
    if not out: out.append({"icon":"🌟","priority":"low","title":"You're in Great Shape — Keep It Up!","body":"All indicators are healthy. Consistent sleep, social connection and light revision sessions will keep you there.","tag":"Wellbeing"})
    return out[:6]

def study_plan(level):
    plans={0:[{"day":"Day 1","theme":"Warm Up","tasks":["2 Pomodoros on your favourite subject","Review last week's notes lightly","30-min outdoor walk","Sleep by 11pm"]},
               {"day":"Day 2","theme":"Consolidate","tasks":["3 Pomodoros on priority subject","Active recall — close notes and write","Study buddy session","No screens 30 min before bed"]},
               {"day":"Day 3","theme":"Practice","tasks":["Timed past exam questions","Mark weak areas","20-min exercise","Prepare materials for next 4 days"]}],
           1:[{"day":"Day 1","theme":"Reset & Plan","tasks":["List every subject + key topics","Assign subjects to specific days","1 Pomodoro on the subject you fear most","Sleep by 10:30pm — non-negotiable"]},
               {"day":"Day 2","theme":"Deep Work","tasks":["4 Pomodoros on subject 1","Midday: 10-min breathing","Active recall: teach topic aloud","No social media after 9pm"]},
               {"day":"Day 3","theme":"Build Momentum","tasks":["4 Pomodoros on subject 2","Spaced repetition of yesterday","20-min walk","Track completed vs remaining"]},
               {"day":"Day 4","theme":"Fill Gaps","tasks":["Only the 2 weakest topics","Flashcards for formulas","Peer study session","8 hours sleep — protect this"]}],
           2:[{"day":"Day 1","theme":"Emergency Reset","tasks":["No books today — intentional rest","20-min walk minimum","Contact counsellor or trusted friend","Sleep by 10pm — this is intervention #1"]},
               {"day":"Day 2","theme":"Gentle Restart","tasks":["1 Pomodoro only on lowest-stakes subject","5-min brain dump journaling","Eat a proper meal","10-min guided breathing"]},
               {"day":"Day 3","theme":"Slow Build","tasks":["2 Pomodoros on highest-priority subject","Single-page summary of one topic","Text one person you trust","Fixed sleep time — no all-nighter"]},
               {"day":"Day 4","theme":"Focus","tasks":["3 Pomodoros — momentum built","5 exam questions only","10 min physical activity","Celebrate: you got through a hard week"]}]}
    base=plans[level]
    base.append({"day":"Exam Day","theme":"Trust Your Preparation","tasks":["Light breakfast","5-min breathing before leaving","Arrive 15 min early","Trust the work you've done ✓"]})
    return base

@app.route('/')
def index(): return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        feat=request.get_json().get('features',{})
        s=float(feat.get('sleep_hours',6.5));st=float(feat.get('study_hours',6))
        ac=float(feat.get('academic_stress',5));so=float(feat.get('social_support',5.5))
        cg=float(feat.get('cgpa',7));ph=float(feat.get('physical_act',3.5))
        fi=float(feat.get('financial_stress',0));jo=float(feat.get('part_time_job',0))
        yr=float(feat.get('year',2));ag=float(feat.get('age',20));at=float(feat.get('attendance',78))

        xf=np.array([engineer(s,st,ac,so,cg,ph,fi,jo,yr,ag,at)])
        xn=(xf-MEAN)/SCALE

        probs=(ensemble_fwd(xn,ENSEMBLE) if USE_ENS else ann_fwd(xn,WEIGHTS,BIASES))[0]
        cls=int(np.argmax(probs))

        dep=int(round(reg_fwd(xn,rj['dep']['W'],rj['dep']['b'])[0]*100))
        anx=int(round(reg_fwd(xn,rj['anx']['W'],rj['anx']['b'])[0]*100))
        hlt=int(round(reg_fwd(xn,rj['hlt']['W'],rj['hlt']['b'])[0]*100))

        fd={k:float(feat.get(k,0)) for k in RAW_ORDER}
        return jsonify({'success':True,'stress_class':cls,'stress_label':LABELS[cls],
            'stress_color':COLORS[cls],'stress_pct':int(round(float(np.max(probs))*100)),
            'overall_pct':int(round(probs[0]*20+probs[1]*55+probs[2]*90)),
            'probabilities':{'low':round(float(probs[0]),4),'moderate':round(float(probs[1]),4),'high':round(float(probs[2]),4)},
            'dep_risk':dep,'anx_risk':anx,'health_score':hlt,
            'suggestions':suggestions(fd,cls,dep/100,anx/100),
            'study_plan':study_plan(cls),
            'raw_input':xf[0].tolist(),'normalised':xn[0].tolist(),'ensemble_used':USE_ENS})
    except Exception as e:
        import traceback
        return jsonify({'success':False,'error':str(e),'trace':traceback.format_exc()}),500

@app.route('/api/metrics')
def get_metrics():
    return jsonify({'success':True,'accuracy':mets['accuracy'],'f1_weighted':mets['f1_weighted'],
        'roc_auc':mets['roc_auc'],'confusion_matrix':mets['confusion_matrix'],
        'train_loss':mets['train_loss'],'val_loss':mets['val_loss'],
        'train_acc':mets.get('train_acc',[]),'val_acc':mets.get('val_acc',[]),
        'class_report':mets['class_report'],'architecture':md['layer_sizes'],
        'n_features':md.get('n_features',17),'ensemble_size':len(ENSEMBLE),
        'feature_names':md['feature_names'],'n_weights':sum(np.array(w).size for w in WEIGHTS)})

@app.route('/api/health')
def health():
    return jsonify({'status':'ok','model':'ensemble' if USE_ENS else 'single',
        'accuracy':mets['accuracy'],'n_models':len(ENSEMBLE)})

if __name__=='__main__':
    app.run(debug=True,port=5000)
