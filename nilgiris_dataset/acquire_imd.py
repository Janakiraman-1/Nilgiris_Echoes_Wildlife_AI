"""IMD public annual rainfall archive. Research-use only until rights for redistribution confirmed."""
from geography import ROOT
import urllib.request,urllib.parse,concurrent.futures,hashlib,json,datetime
url='https://www.imdpune.gov.in/cmpg/Griddata/RF25.php'
def fetch(y):
 p=ROOT/f'data/raw/government/IMD_rainfall_025_{y}.nc'
 try:
  if not p.exists():
   req=urllib.request.Request(url,data=urllib.parse.urlencode({'RF25':str(y)}).encode(),headers={'Referer':'https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html','User-Agent':'EcoDiscover-X academic research'})
   t=p.with_suffix('.nc.part');k=0
   with urllib.request.urlopen(req,timeout=60) as r,t.open('wb') as f:
    while b:=r.read(1024*1024):
     k+=len(b)
     if k>100*1024**2:raise ValueError('annual file exceeds 100 MiB cap')
     f.write(b)
   with t.open('rb') as f:
    if f.read(3)!=b'CDF':raise ValueError('not NetCDF')
   t.rename(p)
  from scipy.io import netcdf_file
  with netcdf_file(p,'r',mmap=False) as d:
   print(y,[(k,v.shape) for k,v in d.variables.items()],flush=True)
  with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  return dict(source_id='G03',path=str(p.relative_to(ROOT)),url=url+' (POST RF25='+str(y)+')',retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='downloaded_validated_container',bytes=p.stat().st_size,sha256=h)
 except Exception as e:return dict(source_id='G03',path=str(p.relative_to(ROOT)),url=url,status='failed',error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:rows=list(ex.map(fetch,[2024,2025]))
p=ROOT/'data/manifests/imd_acquisition.json';p.write_text(json.dumps(rows,indent=2));print(rows)
