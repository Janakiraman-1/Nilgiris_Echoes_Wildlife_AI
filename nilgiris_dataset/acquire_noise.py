"""Small external ESC-10 negative-control subset. Not Nilgiris data."""
import urllib.request,csv,hashlib,concurrent.futures,datetime,collections
from geography import ROOT
from acquire_media import csvwrite,FIELDS
base='https://raw.githubusercontent.com/karolpiczak/ESC-50/master/'
d=ROOT/'data/raw/research/esc50';d.mkdir(parents=True,exist_ok=True)
def get(url,path,cap=3*1024**2):
 if not path.exists():
  with urllib.request.urlopen(url,timeout=30) as r:
   b=r.read(cap+1)
  if len(b)>cap:raise ValueError('cap')
  path.write_bytes(b)
 return path.read_bytes()
get(base+'meta/esc50.csv',d/'esc50.csv')
get(base+'LICENSE',d/'LICENSE')
rows=list(csv.DictReader((d/'esc50.csv').open()))
selected=[]
# Up to five distinct original recordings per category; ESC-10 only, CC BY 3.0.
for cat in ('rain','chainsaw','crackling_fire','helicopter'):
 seen=set()
 for r in rows:
  if r['category']!=cat or r['esc10']!='True' or r['src_file'] in seen:continue
  selected.append(r);seen.add(r['src_file'])
  if len(seen)>=5:break
def one(r):
 f=r['filename'];p=ROOT/'data/raw/audio'/('ESC10-'+f);u=base+'audio/'+f
 c={'media_id':'ESC10-'+f,'source_id':'R04','occurrence_id':r['src_file'],'dataset_key':'ESC-50','modality':'audio','capture_type':'external_environmental_noise','scientific_name':'','species':'','class':'','event_date':'','region_status':'external_geography_unverified','group_id':'ESC-'+r['src_file'],'basis_of_record':'dataset_labeled_audio','identification_verification':'ESC-10 category annotation','media_license':'https://creativecommons.org/licenses/by/3.0/','occurrence_license':'https://creativecommons.org/licenses/by/3.0/','creator':'ESC-50 contributors; Freesound original source '+r['src_file'],'publisher':'Karol J. Piczak / ESC-50','source_url':'https://github.com/karolpiczak/ESC-50','media_reference':'https://freesound.org/s/'+r['src_file']+'/','download_url':u,'relative_path':str(p.relative_to(ROOT)),'status':'pending','modality_available':'one','cross_modal_relationship':'unavailable','label_scope':'environmental category: '+r['category']}
 try:
  b=get(u,p)
  if b[:4]!=b'RIFF':raise ValueError('not WAV')
  c.update(status='downloaded_pending_decode',bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 except Exception as e:c.update(status='download_failed_or_capped',error=str(e))
 print(c['media_id'],c['status'],flush=True);return c
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:out=list(ex.map(one,selected))
csvwrite(ROOT/'data/manifests/noise_acquisition.csv',out,FIELDS)
