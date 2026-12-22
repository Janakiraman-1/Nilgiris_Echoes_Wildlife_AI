"""Conservative provisional split. Group observation, contributor/day and duplicate links.
No claim of site-disjoint evaluation because citizen science sites/deployments unknown.
"""
import csv,collections,hashlib,json,argparse
from geography import ROOT
from acquire_media import csvwrite
M=ROOT/'data/manifests'
def read(p):return list(csv.DictReader(p.open(newline='',encoding='utf-8')))
class UF:
 def __init__(self,keys):self.p={k:k for k in keys}
 def get(self,k):
  if self.p[k]!=k:self.p[k]=self.get(self.p[k])
  return self.p[k]
 def union(self,a,b):
  if a in self.p and b in self.p:self.p[self.get(b)]=self.get(a)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--holdout-species',action='append',default=[]);ap.add_argument('--seed',default='EcoDiscover-X-2026');a=ap.parse_args()
 rows=read(M/'audio_manifest.csv')+read(M/'image_manifest.csv');uf=UF([r['media_id'] for r in rows]);keys={}
 for r in rows:
  # No location/trap deployment in raw candidate records. Group by full contributor identity across days,
  # observation ID, reported session, and all same occurrence media. Unknown contributor: dataset-wide.
  keyset=[('occ',r['dataset_key'],r['occurrence_id']),('session',r['group_id'])]
  if r['source_id']!='R04': keyset += [('contributor',r['dataset_key'],(r.get('creator') or r.get('rights_holder') or 'unknown').strip().casefold())]
  for k in keyset:
   if k in keys:uf.union(r['media_id'],keys[k])
   else:keys[k]=r['media_id']
 for r in read(M/'duplicate_records.csv'):uf.union(r['record_id'],r['related_id'])
 groups=collections.defaultdict(list)
 for r in rows:groups[uf.get(r['media_id'])].append(r)
 known_groups=collections.defaultdict(set)
 for g,rr in groups.items():
  for r in rr:
   if r['eligible_for_provisional_split']=='yes' and r['species'] and r['source_id']!='R04':known_groups[r['species']].add(g)
 # Choose only for this demonstration. Explicit user labels recommended before real evaluation.
 hold=set(a.holdout_species)
 if not hold:
  feasible=sorted(known_groups,key=lambda s:(-len(known_groups[s]),s))
  hold=set(feasible[:min(2,len(feasible))])
 target_groups={g for s in hold for g in known_groups.get(s,set())}
 def order(g):return hashlib.sha256((a.seed+g).encode()).hexdigest()
 rest=sorted([g for g,rr in groups.items() if g not in target_groups and any(r['source_id']!='R04' and r['eligible_for_provisional_split']=='yes' and r['species'] not in hold for r in rr)],key=order)
 # Allocate groups, not clips. Preserve at least one per set when possible.
 n=len(rest);nt=max(1,round(.2*n)) if n>=3 else 0;nv=max(1,round(.15*n)) if n>=3 else 0
 assignment={g:('test' if i<nt else 'validation' if i<nt+nv else 'train') for i,g in enumerate(rest)}
 out=collections.defaultdict(list)
 for g,rr in groups.items():
  for r in rr:
   reason='';split='review_pool'
   if r['eligible_for_provisional_split']!='yes':reason='quality, duplicate, or geographic flag; raw retained'
   elif r['source_id']=='R04':split='noise_pool';reason='external labeled negative control'
   elif g in target_groups:
    if r['species'] in hold:split='unknown_pool';reason='simulated task-heldout taxon; not new species'
    else:reason='co-group with held-out taxon; exclude from known partitions'
   elif g in assignment:split=assignment[g];reason='provisional grouped partition; weak labels'
   else:reason='no eligible group'
   out[split].append({'media_id':r['media_id'],'source_id':r['source_id'],'relative_path':r['relative_path'],'modality':r['modality'],'species':r['species'],'component_group':g,'split':split,'reason':reason,'sha256':r['sha256'],'cross_modal_relationship':'unavailable'})
 fields=['media_id','source_id','relative_path','modality','species','component_group','split','reason','sha256','cross_modal_relationship']
 for split in ['train','validation','test','unknown_pool','noise_pool','review_pool']:
  p=ROOT/'data/splits'/split/'manifest.csv';csvwrite(p,out[split],fields)
 # Ensure group/hash no overlap across training/val/test/unknown. Do not assert site separation.
 trainlike=['train','validation','test','unknown_pool']
 for i in range(len(trainlike)):
  for j in range(i):
   x,y=out[trainlike[i]],out[trainlike[j]]
   assert not ({r['component_group'] for r in x}&{r['component_group'] for r in y})
   assert not ({r['sha256'] for r in x}&{r['sha256'] for r in y})
 for split in ['train','validation','test']:assert not ({r['species'] for r in out[split]}&hold)
 report={'heldout_species':sorted(hold),'counts':{s:len(out[s]) for s in ['train','validation','test','unknown_pool','noise_pool','review_pool']},'groups':{s:len(set(r['component_group'] for r in out[s])) for s in out},'species':{s:len(set(r['species'] for r in out[s] if r['species'])) for s in out},'group_hash_leakage_check':'passed','site_deployment_leakage':'untestable: source sites/deployments unavailable','weak_labels':'not validated benchmark; unseen to task classifier only','seed':a.seed}
 (ROOT/'data/reports/split_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
