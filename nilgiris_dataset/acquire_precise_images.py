"""Second small pilot prioritizing reported coordinate uncertainty <=1km.
Does not claim camera-trap origin. Prior media acquisition log is preserved.
"""
import csv,json,urllib.parse,concurrent.futures
from geography import ROOT,polys
from acquire_media import BASE,openurl,candidates,choose,download,csvwrite,FIELDS
M=ROOT/'data/manifests';d=ROOT/'data/raw/metadata/gbif_api'
old=list(csv.DictReader((M/'media_acquisition.csv').open()))
log=json.loads((M/'gbif_queries.json').read_text());records=[]
for cls in [212,359,131,216,None]:
 q={'country':'IN','hasCoordinate':'true','decimalLatitude':'11.185,11.706','decimalLongitude':'76.233,77.015','kingdomKey':1,'mediaType':'StillImage','coordinateUncertaintyInMeters':'0,1000','limit':100,'offset':0}
 if cls:q['classKey']=cls
 url=BASE+'?'+urllib.parse.urlencode(q);p=d/f'StillImage_precise_{cls or "all"}.json'
 try:
  if not p.exists():
   with openurl(url) as resp:b=resp.read()
   data=json.loads(b);p.write_bytes(b)
  else:data=json.loads(p.read_bytes())
  records+=data['results'];log.append(dict(query=url,path=str(p.relative_to(ROOT)),result_count=data['count'],page_records=len(data['results'])))
 except Exception as e:log.append(dict(query=url,error=str(e)))
oldmap={r['media_id']:r for r in old}
cs=candidates(list({r['key']:r for r in records}.values()),'StillImage',polys())
eligible=[r for r in cs if r['region_status']=='district_inside_reported_uncertainty' and r['media_id'] not in oldmap]
sel=choose(eligible,25);print('precision candidates',len(eligible),'selected',len(sel),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for r in ex.map(download,sel):print(r['media_id'],r['status'],r.get('error',''),flush=True)
for r in cs:
 if r['media_id'] not in oldmap:oldmap[r['media_id']]=r
csvwrite(M/'media_acquisition.csv',list(oldmap.values()),FIELDS)
(M/'gbif_queries.json').write_text(json.dumps(log,indent=2))
