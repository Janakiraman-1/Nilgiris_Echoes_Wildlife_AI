"""Bounded, resumable GBIF-mediated pilot. Individual media licences checked; not camera traps."""
from pathlib import Path
import argparse, urllib.request, urllib.parse, json, csv, hashlib, datetime, time, collections, concurrent.futures, shutil, re
from geography import ROOT,polys,region
BASE='https://api.gbif.org/v1/occurrence/search'
M=ROOT/'data/manifests'; R=ROOT/'data/raw'
def csvwrite(p,rs,fields):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rs)
def openurl(u):return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'EcoDiscover-X research data pilot/1.0'}),timeout=30)
def allowed(l):
    l=(l or '').strip().lower()
    return bool(re.search(r'creativecommons\.org/(?:licenses/by/[1-4]\.0(?:/|$)|publicdomain/zero/1\.0(?:/|$))',l))
def fetch_records(kind,pages):
    folder=R/'metadata'/'gbif_api';folder.mkdir(parents=True,exist_ok=True);records=[];counts=[]
    # Each class query reserves representation; audio uses all animals and pages to end.
    classes=[None] if kind=='Sound' else [212,359,358,131,216,None]
    for cls in classes:
        for offset in range(0,pages*100,100):
            q={'country':'IN','hasCoordinate':'true','decimalLatitude':'11.185,11.706','decimalLongitude':'76.233,77.015','kingdomKey':1,'mediaType':kind,'limit':100,'offset':offset}
            if cls:q['classKey']=cls
            url=BASE+'?'+urllib.parse.urlencode(q)
            p=folder/f'{kind}_{cls or "all"}_{offset}.json'
            try:
                if not p.exists():
                    with openurl(url) as r:b=r.read()
                    d=json.loads(b);p.write_bytes(b)
                else:d=json.loads(p.read_bytes())
                counts.append({'query':url,'path':str(p.relative_to(ROOT)),'result_count':d['count'],'page_records':len(d['results']),'offset':offset})
                records.extend(d['results'])
                if d.get('endOfRecords'):break
                time.sleep(.2)
            except Exception as e:counts.append({'query':url,'error':str(e)});break
    return list({str(r['key']):r for r in records}.values()),counts
FIELDS=['media_id','source_id','occurrence_id','dataset_key','modality','capture_type','scientific_name','species','taxon_key','taxon_rank','taxonomic_status','class','event_date','coordinate_uncertainty_m','region_status','group_id','basis_of_record','identification_verification','media_license','occurrence_license','creator','rights_holder','publisher','source_url','media_reference','download_url','relative_path','status','bytes','sha256','error','modality_available','cross_modal_relationship','label_scope']
def candidates(rows,kind,ps):
    out=[]
    for r in rows:
        geo=region(r.get('decimalLatitude'),r.get('decimalLongitude'),r.get('coordinateUncertaintyInMeters'),ps)
        if not geo.startswith('district_'):continue
        if not r.get('species'):continue
        if not allowed(r.get('license')):continue
        for i,m in enumerate(r.get('media',[])):
            if m.get('type')!=kind or not allowed(m.get('license')) or not m.get('identifier') or not (m.get('creator') or m.get('rightsHolder')):continue
            u=m['identifier']
            if not u.startswith('https://'):continue
            # No specimen images (preserved specimens) and no camera-trap claim without protocol.
            if r.get('basisOfRecord') not in ['HUMAN_OBSERVATION','MACHINE_OBSERVATION','OBSERVATION']:continue
            sid=f"GBIF-{r['key']}-{i}";ext=Path(urllib.parse.urlparse(u).path).suffix.lower()
            valid=['.wav','.flac','.mp3','.m4a','.ogg','.aif','.aiff','.aac'] if kind=='Sound' else ['.jpg','.jpeg','.png','.webp']
            if ext not in valid:continue
            mod='audio' if kind=='Sound' else 'images'
            capture='focal_or_weak_sound_observation' if kind=='Sound' else 'wildlife_photo_not_verified_camera_trap'
            out.append(dict(media_id=sid,source_id='R03',occurrence_id=str(r['key']),dataset_key=r.get('datasetKey'),modality='audio' if kind=='Sound' else 'image',capture_type=capture,scientific_name=r.get('scientificName'),species=r.get('species'),taxon_key=r.get('speciesKey'),taxon_rank=r.get('taxonRank'),taxonomic_status=r.get('taxonomicStatus'),**{'class':r.get('class')},event_date=r.get('eventDate'),coordinate_uncertainty_m=r.get('coordinateUncertaintyInMeters'),region_status=geo,group_id=f"{r.get('datasetKey')}:{r.get('recordedBy','unknown')}:{str(r.get('eventDate',''))[:10]}",basis_of_record=r.get('basisOfRecord'),identification_verification='publisher/GBIF label; source not manually adjudicated',media_license=m.get('license'),occurrence_license=r.get('license'),creator=m.get('creator'),rights_holder=m.get('rightsHolder'),publisher=m.get('publisher'),source_url=f"https://www.gbif.org/occurrence/{r['key']}",media_reference=m.get('references'),download_url=u,relative_path=f'data/raw/{mod}/{sid}{ext}',status='candidate_not_selected',modality_available='one',cross_modal_relationship='unavailable',label_scope='weak occurrence-level presence; not exclusive event annotation'))
    return out
def choose(cs,n):
    # Prefer sound WAV/FLAC, then taxonomic coverage round robin; prefer geographical confidence.
    groups=collections.defaultdict(list)
    for c in sorted(cs,key=lambda c:(c['region_status']!='district_inside_reported_uncertainty', not c['relative_path'].endswith(('.wav','.flac')) if c['modality']=='audio' else False,c['media_id'])):groups[c['species']].append(c)
    selected=[]
    while groups and len(selected)<n:
        for k in sorted(list(groups)):
            selected.append(groups[k].pop(0))
            if not groups[k]:del groups[k]
            if len(selected)>=n:break
    return selected
def download(c):
    p=ROOT/c['relative_path'];p.parent.mkdir(parents=True,exist_ok=True)
    limit=12*1024**2 if c['modality']=='audio' else 6*1024**2
    try:
        if not p.exists():
            if shutil.disk_usage(ROOT).free<2*limit:raise ValueError('low disk space')
            t=p.with_suffix(p.suffix+'.part')
            with openurl(c['download_url']) as r:
                n=r.headers.get('Content-Length')
                if n and int(n)>limit:raise ValueError('file exceeds per-file pilot cap')
                actual=0
                with t.open('wb') as f:
                    while b:=r.read(256*1024):
                        actual+=len(b)
                        if actual>limit:raise ValueError('file exceeds pilot cap')
                        f.write(b)
                if actual==0:raise ValueError('empty response')
                if r.headers.get('Content-Type','').lower().startswith(('text/html','application/json')):raise ValueError('not media response')
            t.rename(p)
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        c.update(status='downloaded_pending_decode',bytes=p.stat().st_size,sha256=h)
    except Exception as e:c.update(status='download_failed_or_capped',error=str(e))
    return c
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audio-limit',type=int,default=35);ap.add_argument('--image-limit',type=int,default=35);ap.add_argument('--audio-pages',type=int,default=5);ap.add_argument('--image-pages',type=int,default=1);ap.add_argument('--manifest-only',action='store_true');a=ap.parse_args();ps=polys()
    if not ps:raise SystemExit('District polygon not available')
    allc=[];queries=[]
    for kind,pages,limit in [('Sound',a.audio_pages,a.audio_limit),('StillImage',a.image_pages,a.image_limit)]:
        rr,qq=fetch_records(kind,pages);queries+=qq
        cc=candidates(rr,kind,ps);print(kind,'screened records',len(rr),'eligible media',len(cc),flush=True)
        sel=choose(cc,limit)
        if not a.manifest_only:
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                for c in ex.map(download,sel): print(c['media_id'],c['status'],c.get('bytes'),c.get('error',''),flush=True)
        allc+=cc
    (M/'gbif_queries.json').write_text(json.dumps(queries,indent=2))
    csvwrite(M/'media_acquisition.csv',allc,FIELDS)
if __name__=='__main__':main()
