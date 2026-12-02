#!/usr/bin/env python3
"""Score two independent raters, report 3-way agreement and binary consensus metrics.
Run `python score_blinded_val_study.py OUTPUT_DIR` after both CSVs completed.
No hypothesis is pre-accepted: the script reports whatever raters found.
"""
import csv,json,math,sys
from pathlib import Path
assert len(sys.argv)==2
base=Path(sys.argv[1]);files=['RATER_1.csv','RATER_2.csv','PRIVATE_LABEL_KEY_DO_NOT_SHARE.csv']
r1,r2,key=[[x for x in csv.DictReader((base/f).open(newline='',encoding='utf8'))] for f in files]
assert len(r1)==len(r2)==len(key)==80,'NEED_EXACTLY_80_ROWS'
assert [x['id'] for x in r1]==[x['id'] for x in r2]==[x['id'] for x in key]
lab=('yes','no','unsure')
for r in r1+r2:assert r['judgment'].strip().lower() in lab,'INCOMPLETE_OR_INVALID_JUDGMENT'
x=[r['judgment'].strip().lower() for r in r1]; y=[r['judgment'].strip().lower() for r in r2]
po=sum(a==b for a,b in zip(x,y))/80
pe=sum((x.count(z)/80)*(y.count(z)/80) for z in lab)
kappa=(po-pe)/(1-pe) if pe!=1 else None
both=[(z,x[i],y[i]) for i,z in enumerate(key)]
unanimous=[(z,a) for z,a,b in both if a==b and a in ('yes','no')]
conf={'TP':0,'FP':0,'TN':0,'FN':0}
for z,a in unanimous:
 b=z['auto_clear']=='1'
 if b and a=='yes':conf['TP']+=1
 if b and a=='no':conf['FP']+=1
 if not b and a=='no':conf['TN']+=1
 if not b and a=='yes':conf['FN']+=1
metrics={'agreement_all_80':po,'cohen_kappa_three_category':kappa,
 'independent_agreement_count':sum(a==b for a,b in zip(x,y)),
 'unanimous_binary_n':len(unanimous),'excluded_disagreements_or_uncertain':80-len(unanimous),'confusion_auto_vs_human':conf,
 'auto_positive_human_no_rate':conf['FP']/(conf['TP']+conf['FP']) if conf['TP']+conf['FP'] else None,
 'overall_agreement_on_unanimous_subset':(conf['TP']+conf['TN'])/len(unanimous) if unanimous else None,
 'auto_positive_and_negative_forced_balanced':True}
(base/'HUMAN_STUDY_SCORES.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics,ensure_ascii=False,indent=2))
print('DO_NOT_INTERPRET_BALANCED_SAMPLE_ACCURACY_AS_NATURAL_PREVALENCE_AGREEMENT')
