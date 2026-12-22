"""Acquire verified public reference archives without changing originals."""
from pathlib import Path
import urllib.request, concurrent.futures, hashlib, zipfile, json, datetime, shutil, sys
ROOT=Path(__file__).resolve().parent
SOURCES=[
 ("G01","data/raw/government/district_nwic_geojson.zip","https://nwdp.nwic.gov.in/dataset/6c1af675-1dec-4927-882c-c1ba9d73f76b/resource/8d9aa2e9-9806-4f26-a4ac-48ba21e9b96d/download/district_nwic_geojson.zip",250*1024**2,"ZIP"),
 ("R01","data/raw/research/ncf_plants_v1.zip","https://cloud.gbif.org/asia/archive.do?r=ncf-nrp-plants-surveys&v=1.0",5*1024**2,"ZIP"),
 ("R02","data/raw/research/ncf_mammals_v1.zip","https://cloud.gbif.org/asia/archive.do?r=anam-mammals-2023-26&v=1.0",10*1024**2,"ZIP"),
 ("G02","data/raw/government/nilgiris_handbook_2024_2025.pdf","https://cdn.s3waas.gov.in/s339461a19e9eddfb385ea76b26521ea48/uploads/2026/07/17842881578409.pdf",15*1024**2,"PDF"),
]
def get(s):
 sid,rel,url,cap,fmt=s
 p=ROOT/rel; p.parent.mkdir(parents=True,exist_ok=True)
 info={"source_id":sid,"path":rel,"url":url,"retrieved_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"status":"failed"}
 try:
  if not p.exists():
   with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"EcoDiscover-X academic data acquisition/1.0"}),timeout=45) as r:
    n=r.headers.get("Content-Length")
    if n and int(n)>cap: raise ValueError(f"File exceeds cap {n}>{cap}")
    if shutil.disk_usage(ROOT).free<cap*2: raise ValueError("insufficient disk")
    tmp=p.with_suffix(p.suffix+".part")
    k=0
    with tmp.open("wb") as f:
     while b:=r.read(1024*1024):
      k+=len(b)
      if k>cap: raise ValueError("cap exceeded")
      f.write(b)
    if fmt=="ZIP":
     with zipfile.ZipFile(tmp) as z:
      if z.testzip(): raise ValueError("ZIP CRC failed")
    elif fmt=="PDF":
     with tmp.open("rb") as f:
      if f.read(5)!=b"%PDF-": raise ValueError("Not PDF")
    tmp.rename(p)
  if fmt=="ZIP":
   with zipfile.ZipFile(p) as z: assert z.testzip() is None
  else:
   with p.open("rb") as f: assert f.read(5)==b"%PDF-"
  info.update(status="downloaded_validated_container",bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open("rb"),"sha256").hexdigest())
 except Exception as e:info["error"]=str(e)
 print(sid,info.get("status"),info.get("bytes"),info.get("error",""),flush=True)
 return info
if __name__=="__main__":
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex: out=list(ex.map(get,SOURCES))
 (ROOT/"data/manifests/reference_acquisition.json").write_text(json.dumps(out,indent=2))
