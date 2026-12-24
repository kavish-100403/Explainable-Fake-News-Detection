"""Build data/prepared.pkl: cleaned articles, split so that whole sources are held out.

part: train; dev (tuning sources); test (sealed sources); seen (held-back articles from training sources)
"""
import glob
import hashlib
import multiprocessing as mp
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from text_cleaning import clean_text


def load_original():
    d = pd.read_csv("new_model/news.csv", low_memory=False, encoding="utf-8", encoding_errors="replace")
    d = d.dropna(subset=["text", "label"])
    d = d[d["label"].isin(["0", "1"])]
    d["text"] = d["text"].astype(str)
    return d


TEST={'bbc.co.uk':'bbc','bbc.com':'bbc','npr.org':'npr','nytimes.com':'nytimes','washingtonpost.com':'washpost','cbc.ca':'cbc','indianexpress.com':'indianexpress','abc.net.au':'abc_au','straitstimes.com':'straitstimes','irishtimes.com':'irishtimes','cnn.com':'cnn'}
DEV={'theguardian.com':'guardian','usatoday.com':'usatoday','globalnews.ca':'globalnews','hindustantimes.com':'hindustantimes','cbsnews.com':'cbsnews'}
TRAIN='''channelnewsasia.com nationalpost.com metronews.ca seattletimes.com nzherald.co.nz abcnews.go.com nbcnews.com ft.com therecord.com financialexpress.com newindianexpress.com forbes.com theglobeandmail.com nation.com.pk philly.com smh.com.au telegraph.co.uk chicagotribune.com latimes.com firstpost.com moneycontrol.com economictimes.indiatimes.com business-standard.com thenews.com.pk breakingnews.ie nydailynews.com wtop.com triblive.com ndtv.com abc13.com scotsman.com thestar.com chicago.suntimes.com perthnow.com.au houstonchronicle.com mlive.com cleveland.com espn.com cnbc.com reviewjournal.com livemint.com phys.org nj.com news18.com newsday.com japantimes.co.jp ctvnews.ca wsj.com businesstimes.com.sg scroll.in vanguardngr.com time.com techcrunch.com thewest.com.au taipeitimes.com bloomberg.com charlotteobserver.com timeslive.co.za yorkshirepost.co.uk theage.com.au voanews.com miamiherald.com koreaherald.com newsobserver.com irishexaminer.com denverpost.com mercurynews.com nola.com masslive.com kansascity.com independent.ie star-telegram.com sandiegouniontribune.com itv.com rappler.com dailyherald.com startribune.com baltimoresun.com scmp.com detroitnews.com deccanchronicle.com independent.co.uk montrealgazette.com vancouversun.com orlandosentinel.com theconversation.com premiumtimesng.com freep.com cnet.com variety.com si.com eurekalert.org mansionglobal.com people.com'''.split()
def main():
    d=load_original(); d=pd.concat([d[d.label=='0'].sample(42000,random_state=5),d[d.label=='1'].sample(62000,random_state=5)]); o=[(t,int(l),'india' if l=='0' else 'bin','train') for t,l in zip(d.text,d.label)]
    for f,l,s in(('old_model/True.csv',0,'reuters'),('old_model/Fake.csv',1,'isot')): o+=[(t,l,s,'train') for t in pd.read_csv(f).text.dropna()]
    d=pd.read_csv('Testing/fake_news_database1.csv',low_memory=False); d=d[(d.language=='english')&(d.type!='satire')].dropna(subset=['text','site_url'])
    def part(s): h=int(hashlib.md5(s.encode()).hexdigest(),16)%10; return 'test' if h<3 else 'dev' if h<5 else 'train'
    o+=[(t,1,'web:'+s,part(s)) for t,s in zip(d.text,d.site_url)]
    c=pd.concat(pd.read_parquet(f,columns=['domain','text']) for f in glob.glob('data/cc_news/*.parquet')); c['domain']=c.domain.str.replace(r'^(www|edition)\.','',regex=True)
    c=c.drop_duplicates('text')
    for m,p,n in((TEST,'test',600),(DEV,'dev',600),({x:x for x in TRAIN},'train',900)):
        q=c[c.domain.isin(m)]; q=q.sample(frac=1,random_state=3).groupby('domain').head(n)
        o+=[(t,0,'cc:'+m[x],p) for t,x in zip(q.text,q.domain)]
    d=pd.DataFrame(o,columns=['raw','label','src','part'])
    d['raw']=d.raw.str[:8000]
    with mp.Pool(8) as p: d['text']=p.map(clean_text,d.raw,chunksize=1000)
    d['nw']=d.text.str.split().str.len(); d=d[d.nw>=20]; d['key']=d.text.str[:200]
    d=d.sort_values('part',key=lambda s:s.map({'test':0,'dev':1,'train':2}),kind='stable').drop_duplicates('key').drop(columns=['key'])
    d['grp']=d.src.str.split(':').str[0]; d=d.sample(frac=1,random_state=42).reset_index(drop=True)
    # same-source check: hold back 1000 per big training source
    i=pd.concat([g[:1000] for _,g in d[d.part=='train'].groupby('grp')]).index; d.loc[i,'part']='seen'
    print(d.groupby(['part','label','grp']).agg(n=('nw','size'),sources=('src','nunique'),words=('nw','median')).to_string())
    print(d[(d.part=='test')&(d.label==0)].src.value_counts().to_dict()); d.drop(columns=['raw']).to_pickle('data/prepared.pkl')
if __name__=='__main__': main()
