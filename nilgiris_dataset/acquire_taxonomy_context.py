"""Retrieve normalized GBIF records for NCF references; source archives remain authoritative."""
from geography import ROOT
import urllib.request,urllib.parse,json,time
from pathlib import Path
base='https://api.gbif.org/v1/occurrence/search'
folder=ROOT/'data/raw/metadata/ncf_gbif';folder.mkdir(parents=True,exist_ok=True)
for name,key in [('plants','009a59cd-831c-46f1-9758-64ccf4f1c899'),('mammals','b219d9b5-ab67-46a2-85b6-278cd7e30f93')]:
 for offset in range(0,5000,300):
  q={'datasetKey':key,'limit':300,'offset':offset}
  url=base+'?'+urllib.parse.urlencode(q);p=folder/f'{name}_{offset}.json'
  try:
   if not p.exists():
    with urllib.request.urlopen(url,timeout=30) as r:b=r.read()
    d=json.loads(b);p.write_bytes(b)
   else:d=json.loads(p.read_bytes())
   print(name,offset,len(d['results']),d['count'],flush=True)
   if d.get('endOfRecords') or len(d['results'])<300:break
   time.sleep(.25)
  except Exception as e:print(name,offset,'failed',str(e),flush=True);break
