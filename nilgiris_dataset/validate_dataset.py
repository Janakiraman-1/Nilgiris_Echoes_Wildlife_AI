"""Verify raw bytes, structured containers, manifests, no claimed real pairs or deployment split."""
import csv,hashlib,json,zipfile,subprocess,collections
from pathlib import Path
from scipy.io import netcdf_file
ROOT=Path(__file__).resolve().parent; D=ROOT/'data'
def rows(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
man=rows(D/'manifests/dataset_manifest.csv')
raw={str(p.relative_to(ROOT)) for p in (D/'raw').rglob('*') if p.is_file() and not p.name.endswith('.part')}
assert raw=={x['relative_path'] for x in man}
for x in man:
 p=ROOT/x['relative_path']; assert p.stat().st_size==int(x['bytes']) and sha(p)==x['sha256'],p
 assert x['source_id'] and x['source_url']
 if p.suffix=='.zip':
  with zipfile.ZipFile(p) as z:assert z.testzip() is None
 elif p.suffix=='.json':json.loads(p.read_text())
 elif p.suffix=='.nc':
  with netcdf_file(p,'r',mmap=False) as n:
   assert n.variables['RAINFALL'].data.shape[1:]==(129,135)
 elif p.suffix=='.pdf':
  subprocess.run(['pdfinfo',str(p)],check=True,stdout=subprocess.DEVNULL)
 elif p.suffix=='.csv':assert rows(p)
 elif p.name=='LICENSE':assert p.read_text()
stat=json.loads((D/'reports/quality_statistics.json').read_text())
assert len(man)==stat['raw_files']
media=rows(D/'manifests/audio_manifest.csv')+rows(D/'manifests/image_manifest.csv')
assert len(media)==108  # frozen 19 Dec 2026 snapshot
assert all(x['cross_modal_relationship']=='unavailable' and x['modality_available']=='one' for x in media)
assert len(rows(D/'manifests/camera_trap_manifest.csv'))==0
assert all(x['media_license'] and x['creator'] or x['rights_holder'] for x in media)
assert {x['relative_path'] for x in media}=={x['relative_path'] for x in man if x['modality'] in ('audio','image')}
split={k:rows(D/'splits'/k/'manifest.csv') for k in ('train','validation','test','unknown_pool','noise_pool','review_pool')}
assert len({x['media_id'] for xx in split.values() for x in xx})==len(media)==sum(map(len,split.values()))
main=('train','validation','test','unknown_pool')
for j,k in enumerate(main):
 for l in main[:j]:
  for field in ('sha256','component_group'):assert not ({x[field] for x in split[k]}&{x[field] for x in split[l]})
held={x['species'] for x in split['unknown_pool']}
assert not held & {x['species'] for k in main[:3] for x in split[k]}
assert not any(x['quality_status']=='decode_failed_review' and x['eligible_for_provisional_split']=='yes' for x in media)
assert all(x['eligible_for_provisional_split']=='yes' for k in main for y in split[k] for x in media if x['media_id']==y['media_id'])
eco=rows(D/'processed/metadata/ecological_metadata.csv')
assert len(eco)==6875
print(json.dumps({'raw_files_all_hashes_verified':len(man),'raw_bytes':sum(int(x['bytes']) for x in man),'media_records':len(media),'audio':sum(x['modality']=='audio' for x in media),'image':sum(x['modality']=='image' for x in media),'media_decode_reviews':sum(x['quality_status']=='decode_failed_review' for x in media),'camera_traps':0,'ecological_rows':len(eco),'split_counts':{k:len(v) for k,v in split.items()},'verified_group_and_hash_disjointness':'pass','site_disjointness':'untestable','note':'Known failed images deliberately retained; validator checks manifest and container integrity, not a fresh decode of all media. Preparation performs decode.'},indent=2))
