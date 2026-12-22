"""Preserve raw; produce auditable quality and metadata manifests. No automatic outlier deletion."""
import argparse,csv,json,hashlib,subprocess,zipfile,re,collections,math,datetime
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageStat
from geography import ROOT,polys,region,build_boundary,DISTRICT,inpoly
from acquire_media import csvwrite,FIELDS
M=ROOT/'data/manifests'; P=ROOT/'data/processed'; Q=ROOT/'data/reports'; RAW=ROOT/'data/raw'
def readcsv(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig',newline=''))) if p.exists() else []
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audio_quality(p):
    j=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)],timeout=30))
    s=next(x for x in j['streams'] if x['codec_type']=='audio')
    fs=int(s['sample_rate']);ch=int(s['channels']);dur=float(s.get('duration') or j['format'].get('duration') or 0)
    if dur<=0 or dur>1800:raise ValueError('duration missing/over processing cap; review')
    # Decode at native rate/channels, no forced high-frequency truncation or irreversible denoise.
    q=subprocess.run(['ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-f','f32le','-'],capture_output=True,timeout=90,check=True)
    x=np.frombuffer(q.stdout,dtype='<f4')
    if not len(x) or not np.isfinite(x).all():raise ValueError('empty or nonfinite PCM')
    rms=float(np.sqrt(np.mean(x.astype(np.float64)**2)));clip=float(np.mean(np.abs(x)>=.999))
    flags=[]
    if rms<1e-5:flags.append('very_low_amplitude_review')
    if clip>.005:flags.append('clipping_review')
    if dur<.25:flags.append('very_short_review')
    return dict(sample_rate=fs,channels=ch,duration_s=round(dur,4),sample_format=s.get('sample_fmt',''),bit_depth=s.get('bits_per_raw_sample') or s.get('bits_per_sample') or '',rms_dbfs=round(20*math.log10(max(rms,1e-12)),3),clipping_fraction=round(clip,7),decoded_pcm_sha256=hashlib.sha256(q.stdout).hexdigest(),quality_flags=';'.join(flags),quality_status='review' if flags else 'readable')
def img_quality(p):
    with Image.open(p) as im:im.verify()
    with Image.open(p) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
        g=np.asarray(im.convert('L').resize((min(w,512),min(h,512))),dtype=np.float32)
        bright=float(g.mean());lap=g[1:-1,:-2]+g[1:-1,2:]+g[:-2,1:-1]+g[2:,1:-1]-4*g[1:-1,1:-1]
        blur=float(np.var(lap)) if lap.size else 0
        small=np.asarray(im.convert('L').resize((9,8)),dtype=np.int16);bits=(small[:,1:]>small[:,:-1]).reshape(-1)
        dh=format(sum(int(b)<<i for i,b in enumerate(bits)),'016x')
        flags=[]
        if min(w,h)<128:flags.append('low_resolution_review')
        if bright<12 or bright>245:flags.append('brightness_review')
        if blur<20:flags.append('blur_review')
    return dict(width=w,height=h,brightness=round(bright,3),laplacian_variance=round(blur,3),dhash=dh,quality_flags=';'.join(flags),quality_status='review' if flags else 'readable')
EXTRA=['quality_status','quality_flags','sample_rate','channels','duration_s','sample_format','bit_depth','rms_dbfs','clipping_fraction','decoded_pcm_sha256','width','height','brightness','laplacian_variance','dhash','duplicate_group','eligible_for_provisional_split']
def validdate(s):
    if not s:return 'missing'
    try:
        for t in s.split('/'):
            # Darwin Core allows truncated ISO dates; check year/month/day only where explicit.
            if re.fullmatch(r'\d{4}',t):continue
            if re.fullmatch(r'\d{4}-\d{2}',t):datetime.date.fromisoformat(t+'-01');continue
            datetime.datetime.fromisoformat(t.replace('Z','+00:00'))
        return 'valid_or_partial_iso'
    except ValueError:return 'review_date'
def media():
    rows=readcsv(M/'media_acquisition.csv')+readcsv(M/'noise_acquisition.csv')
    downloaded=[];removed=[];duplicates=[];seen={};pcm={};imgs=[]
    for c in rows:
        if not c['status'].startswith('downloaded'):continue
        p=ROOT/c['relative_path']
        if not p.is_file():continue
        c=dict(c);c['bytes']=p.stat().st_size;c['sha256']=sha(p)
        try:
            c.update(audio_quality(p) if c['modality']=='audio' else img_quality(p))
        except Exception as e:
            c.update(quality_status='decode_failed_review',quality_flags=str(e),eligible_for_provisional_split='no')
            removed.append({'record_id':c['media_id'],'source':c['source_id'],'reason':'unreadable or decoder review: '+str(e),'action':'exclude provisional split; raw preserved'})
        h=c['sha256']; dup=seen.get(h)
        if not dup and c.get('decoded_pcm_sha256'):dup=pcm.get(c['decoded_pcm_sha256'])
        if dup:
            c['duplicate_group']=dup['media_id'];c['eligible_for_provisional_split']='no'
            duplicates.append({'record_id':c['media_id'],'related_id':dup['media_id'],'type':'exact_bytes' if h==dup['sha256'] else 'exact_decoded_pcm','action':'group/exclude subsequent copy; keep raw','distance':0})
            removed.append({'record_id':c['media_id'],'source':c['source_id'],'reason':'exact duplicate of '+dup['media_id'],'action':'exclude subsequent copy; raw preserved'})
            if c.get('species')!=dup.get('species'):
                dup['quality_flags']+=';conflicting_duplicate_label';dup['eligible_for_provisional_split']='no'
                c['quality_flags']=c.get('quality_flags','')+';conflicting_duplicate_label'
        else:
            seen[h]=c
            if c.get('decoded_pcm_sha256'):pcm[c['decoded_pcm_sha256']]=c
        if c.get('dhash'):
            for prev in imgs:
                d=(int(c['dhash'],16)^int(prev['dhash'],16)).bit_count()
                if d<=5:
                    duplicates.append({'record_id':c['media_id'],'related_id':prev['media_id'],'type':'perceptual_hash_candidate','action':'group for split; manually review; keep both','distance':d})
            imgs.append(c)
        if not c.get('eligible_for_provisional_split'):
            c['eligible_for_provisional_split']='yes' if c.get('quality_status') in ['readable','review'] and (c.get('region_status')=='district_inside_reported_uncertainty' or c['source_id']=='R04') else 'no'
        if c.get('quality_status')=='review':c['eligible_for_provisional_split']='no'
        if c.get('region_status') not in ['district_inside_reported_uncertainty','external_geography_unverified']:
            c['quality_flags']=c.get('quality_flags','')+';geographic_uncertainty_review'
        downloaded.append(c)
    csvwrite(M/'audio_manifest.csv',[r for r in downloaded if r['modality']=='audio'],FIELDS+EXTRA)
    csvwrite(M/'image_manifest.csv',[r for r in downloaded if r['modality']=='image'],FIELDS+EXTRA)
    csvwrite(M/'duplicate_records.csv',duplicates,['record_id','related_id','type','action','distance'])
    csvwrite(M/'removed_records.csv',removed,['record_id','source','reason','action'])
    return downloaded,duplicates,removed
def ncf_metadata(ps):
    cache={}
    for p in (RAW/'metadata/ncf_gbif').glob('*.json'):
        for r in json.loads(p.read_text())['results']:
            if r.get('occurrenceID'):cache[r['occurrenceID']]=r
    out=[];taxonomy={};seen=set();dups=[];flags=[]
    for sid,filename in [('R01','ncf_plants_v1.zip'),('R02','ncf_mammals_v1.zip')]:
        p=RAW/'research'/filename
        if not p.exists():continue
        with zipfile.ZipFile(p) as z:
            rows=list(csv.DictReader((l.decode('utf-8-sig') for l in z.open('occurrence.txt')),delimiter='\t'))
        for i,r in enumerate(rows,2):
            k=r.get('occurrenceID') or r.get('id') or f'{sid}:{i}'
            norm=cache.get(k,{})
            status=region(r.get('decimalLatitude'),r.get('decimalLongitude'),r.get('coordinateUncertaintyInMeters'),ps)
            nbr='publisher_documented_NBR_not_polygon_checked' if sid=='R01' else 'NBR_unverified'
            date=validdate(r.get('eventDate'))
            rawname=r.get('scientificName');canon=norm.get('species') or ''
            # Never silently guess a canonical match where GBIF mapping unknown.
            tstatus='GBIF_backbone_interpreted' if norm.get('speciesKey') else 'unresolved_source_name_preserved'
            source_url='https://www.gbif.org/dataset/'+('009a59cd-831c-46f1-9758-64ccf4f1c899' if sid=='R01' else 'b219d9b5-ab67-46a2-85b6-278cd7e30f93')
            row=dict(record_id=k,source_id=sid,source_file=str(p.relative_to(ROOT)),source_row=i,record_type='occurrence',original_scientific_name=rawname,canonical_species=canon,taxon_key=norm.get('speciesKey',''),taxonomic_status=norm.get('taxonomicStatus',''),taxonomy_verification=tstatus,kingdom=r.get('kingdom'),**{'class':r.get('class')},event_date=r.get('eventDate'),event_time='withheld_in_analysis_table',date_quality=date,district_status=status,nbr_status=nbr,coordinate_uncertainty_m=r.get('coordinateUncertaintyInMeters'),coordinate_visibility='raw only; do not publish',sampling_protocol=r.get('samplingProtocol'),license=r.get('license'),source_url=source_url,context_eligible='yes' if (status=='district_inside_reported_uncertainty' or sid=='R01') and date=='valid_or_partial_iso' and tstatus.startswith('GBIF') else 'review',value='',unit='',metric='',quality_flag='')
            if k in seen:
                dups.append({'record_id':k,'related_id':k,'type':'duplicate_occurrence_id','action':'retain raw; exclude duplicate from context','distance':''});row['context_eligible']='no'
            seen.add(k)
            if 'invalid' in status or 'missing' in status:flags.append({'record_id':k,'source':sid,'reason':status,'action':'flag; raw kept; exclude from location features'})
            out.append(row)
            if rawname:
                tk=(sid,rawname,canon,norm.get('speciesKey',''))
                taxonomy[tk]=dict(source_id=sid,original_scientific_name=rawname,canonical_species=canon,accepted_scientific_name=norm.get('acceptedScientificName',''),observed_synonym=rawname if norm.get('taxonomicStatus')=='SYNONYM' else '',taxon_key=norm.get('speciesKey',''),rank=norm.get('taxonRank',''),status=tstatus,reference_url=('https://www.gbif.org/species/'+str(norm['speciesKey'])) if norm.get('speciesKey') else source_url)
    return out,list(taxonomy.values()),dups,flags
def climate():
    # Verbatim numerical cells manually transcribed from official handbook, printed page 23.
    # Reported actual totals are implausibly high and suspect; no correction inferred.
    months=['2024-06','2024-07','2024-08','2024-09','2024-10','2024-11','2024-12','2025-01','2025-02','2025-03','2025-04','2025-05']
    normal=[194.2,288.4,220.3,172,222.5,180.7,74,20.9,20.9,35.1,67.9,108.3]
    actual=[2478.675,4355.45,1212,615.45,1360.6,654.45,687.95,52.575,.275,455.875,538.55,2870.725]
    out=[]
    def row(month,metric,val,unit,flag,page):
        return dict(record_id=f'G02:{metric}:{month}',source_id='G02',source_file='data/raw/government/nilgiris_handbook_2024_2025.pdf',source_row=page,record_type='district_month_reference',event_date=month,date_quality='month_only',district_status='district_aggregate',nbr_status='not_applicable',coordinate_visibility='no coordinates',license='district website reproduction policy; check third party',source_url='https://nilgiris.nic.in/document/district-statistical-handbook-2024-2025/',metric=metric,value=val,unit=unit,quality_flag=flag,context_eligible='review')
    for m,n,a in zip(months,normal,actual):
        out += [row(m,'normal_rainfall',n,'mm','reference normal, not observed weather','printed p23'),row(m,'reported_actual_rainfall',a,'mm','suspect reported scale/aggregation; do not train until IMD cross-check','printed p23')]
    # Ooty station reported data (printed p18). Preserve 77.7 anomaly as supplied.
    temp_months=['2024-04','2024-05','2024-06','2024-07','2024-08','2024-09','2024-10','2024-11','2024-12','2025-01','2025-02','2025-03']
    mx=[28,28,28,20,21,20,18.8,23.1,77.7,17.8,24.8,25.3];mn=[16,17.2,15,14,14,15.2,15.8,16,8.2,8.4,11.8,15.2]
    for m,a,b in zip(temp_months,mx,mn):
        out += [row(m,'ooty_reported_monthly_mean_max_temperature',a,'C','implausible 77.7 C; quarantine' if a>50 else 'station aggregate; unverified','printed p18'),row(m,'ooty_reported_monthly_mean_min_temperature',b,'C','station aggregate; unverified','printed p18')]
    return out
def imd_metadata(ps):
    from scipy.io import netcdf_file
    out=[]
    for p in sorted((RAW/'government').glob('IMD_rainfall_025_*.nc')):
        with netcdf_file(p,'r',mmap=False) as d:
            lons=d.variables['LONGITUDE'].data; lats=d.variables['LATITUDE'].data; ts=d.variables['TIME'].data; v=d.variables['RAINFALL'].data
            if d.variables['TIME'].units != b'days since 1900-12-31 00:00:00':raise ValueError('Unexpected IMD time units')
            for yi,y in enumerate(lats):
                if not 11.18<=y<=11.71:continue
                for xi,x in enumerate(lons):
                    if not 76.23<=x<=77.02 or not any(inpoly(float(x),float(y),poly) for poly in ps):continue
                    for t,n in zip(ts,v[:,yi,xi]):
                        date=(datetime.date(1900,12,31)+datetime.timedelta(days=float(t))).isoformat()
                        val=float(n)
                        ok=math.isfinite(val) and val>=0
                        out.append(dict(record_id=f'IMD:{date}:{float(y):.2f}:{float(x):.2f}',source_id='G03',source_file=str(p.relative_to(ROOT)),source_row='',record_type='daily_grid_cell',event_date=date,date_quality='calendar_day; IMD accumulation ending 08:30 IST; not event timestamp',district_status='grid_center_inside_district_not_point_measurement',nbr_status='not_checked',coordinate_visibility='public coarse weather grid',grid_latitude=float(y),grid_longitude=float(x),license='IMD research/noncommercial; commercial permission required',source_url='https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html',metric='daily_gridded_rainfall',value=val if ok else '',unit='mm',quality_flag='coarse interpolated grid; not site-level weather' if ok else 'missing / negative fill; not imputed',context_eligible='yes_context_grid_only' if ok else 'no'))
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--rebuild-boundary',action='store_true');a=ap.parse_args()
    if a.rebuild_boundary or not DISTRICT.exists():build_boundary()
    ps=polys();md,dups,rm=media();eco,taxa,ed,ef=ncf_metadata(ps)
    for m in md:
        if m.get('species') and m.get('taxon_key'):
            taxa.append(dict(source_id=m['source_id'],original_scientific_name=m.get('scientific_name'),canonical_species=m['species'],accepted_scientific_name='',observed_synonym='',taxon_key=m['taxon_key'],rank=m.get('taxon_rank'),status='GBIF backbone interpreted; not taxonomic expert verification',reference_url='https://www.gbif.org/species/'+str(m['taxon_key'])))
    uniq={(r['source_id'],r['original_scientific_name'],r['canonical_species'],r['taxon_key']):r for r in taxa}
    eco+=climate()+imd_metadata(ps)
    ecfields=['record_id','source_id','source_file','source_row','record_type','original_scientific_name','canonical_species','taxon_key','taxonomic_status','taxonomy_verification','kingdom','class','event_date','event_time','date_quality','district_status','nbr_status','coordinate_uncertainty_m','coordinate_visibility','grid_latitude','grid_longitude','sampling_protocol','license','source_url','context_eligible','metric','value','unit','quality_flag']
    csvwrite(P/'metadata/ecological_metadata.csv',eco,ecfields)
    csvwrite(P/'metadata/species_taxonomy.csv',list(uniq.values()),['source_id','original_scientific_name','canonical_species','accepted_scientific_name','observed_synonym','taxon_key','rank','status','reference_url'])
    indexfields=['media_id','relative_path','source_id','species','capture_type','label_scope','region_status','quality_status','eligible_for_provisional_split','modality_available','cross_modal_relationship','sha256']
    for name,mode in [('audio','audio'),('images','image')]:
        csvwrite(P/name/'index.csv',[x for x in md if x['modality']==mode],indexfields)
    csvwrite(M/'camera_trap_manifest.csv',[],['media_id','relative_path','species','camera_id','deployment_id','sequence_id','capture_time','source_id','quality_status','license','cross_modal_relationship'])
    csvwrite(M/'duplicate_records.csv',dups+ed,['record_id','related_id','type','action','distance'])
    csvwrite(M/'removed_records.csv',rm+ef,['record_id','source','reason','action'])
    # Manifest of all raw original files (containers and API responses too). Raw coordinate data private.
    file_rows=[];lookup={m['relative_path']:m for m in md}
    refs={}
    for n in ('reference_acquisition.json','imd_acquisition.json'):
        if (M/n).exists():refs.update({x['path']:x for x in json.loads((M/n).read_text())})
    queries={x.get('path'):x.get('query') for x in json.loads((M/'gbif_queries.json').read_text()) if x.get('path')}
    for p in sorted(RAW.rglob('*')):
        if not p.is_file() or p.name.endswith('.part'):continue
        rel=str(p.relative_to(ROOT));r=lookup.get(rel,{});ref=refs.get(rel,{})
        mod=r.get('modality','metadata')
        sid=r.get('source_id') or ref.get('source_id');url=r.get('source_url') or ref.get('url') or queries.get(rel,'')
        lic=r.get('media_license','consult_source_register')
        if not sid:
            if 'esc50' in rel:
                sid='R04';url='https://github.com/karolpiczak/ESC-50/tree/master/'+('meta' if p.name.endswith('.csv') else 'LICENSE')
                lic='source documentation; entire ESC-50 metadata licensed BY-NC'
            elif 'gbif_api' in rel:
                sid='R03';lic='mixed record-level licenses; not all eligible'
            elif 'ncf_gbif' in rel:
                is_plant=p.name.startswith('plants_');sid='R01' if is_plant else 'R02'
                key='009a59cd-831c-46f1-9758-64ccf4f1c899' if is_plant else 'b219d9b5-ab67-46a2-85b6-278cd7e30f93'
                offset=p.stem.rsplit('_',1)[1]
                url=f'https://api.gbif.org/v1/occurrence/search?datasetKey={key}&limit=300&offset={offset}'
                lic='CC BY 4.0 occurrence; individual media licenses not inferred'
        if sid=='G03':lic='research/noncommercial; commercial permission required'
        elif sid in ('R01','R02') and not r:lic='CC BY 4.0 occurrence; individual media licenses not inferred'
        file_rows.append(dict(relative_path=rel,source_id=sid,modality=mod,bytes=p.stat().st_size,sha256=sha(p),scientific_name=r.get('scientific_name',''),region_status=r.get('region_status','reference_or_query_scope'),quality_status=r.get('quality_status','container_verified' if rel in refs else 'raw_reference'),media_license=lic,source_url=url,cross_modal_relationship=r.get('cross_modal_relationship','unavailable')))
    csvwrite(M/'dataset_manifest.csv',file_rows,['relative_path','source_id','modality','bytes','sha256','scientific_name','region_status','quality_status','media_license','source_url','cross_modal_relationship'])
    stats={'raw_files':len(file_rows),'raw_bytes':sum(r['bytes'] for r in file_rows),'media':{k:dict(collections.Counter(r['quality_status'] for r in md if r['modality']==k)) for k in ['audio','image']},'media_region':dict(collections.Counter(r['region_status'] for r in md)),'occurrence_region':dict(collections.Counter(r['district_status'] for r in eco if r['record_type']=='occurrence')),'occurrences_by_source':dict(collections.Counter(r['source_id'] for r in eco if r['record_type']=='occurrence')),'occurrences':sum(r['record_type']=='occurrence' for r in eco),'context_climate_rows':sum(r['record_type']!='occurrence' for r in eco),'imd_daily_grid_rows':sum(r['record_type']=='daily_grid_cell' for r in eco),'imd_valid_rows':sum(r['record_type']=='daily_grid_cell' and r['context_eligible']=='yes_context_grid_only' for r in eco),'taxonomy_rows':len(uniq),'duplicate_pairs':len(dups+ed),'flagged_exclusions':len(rm+ef),'eligible_media':sum(r.get('eligible_for_provisional_split')=='yes' for r in md),'classes':{k:dict(collections.Counter(r['species'] or 'ENV_NOISE' for r in md if r['modality']==k)) for k in ['audio','image']},'source_media_count':dict(collections.Counter(r['source_id'] for r in md))}
    (Q/'quality_statistics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps({k:v for k,v in stats.items() if k!='classes'},indent=2))
if __name__=='__main__':main()
