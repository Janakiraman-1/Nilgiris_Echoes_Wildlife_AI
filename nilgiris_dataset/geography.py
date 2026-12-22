"""True district geometry, not bounding-box labels. EPSG:4326 required."""
import json, math, subprocess, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DISTRICT=ROOT/"data/processed/metadata/nilgiris_district.geojson"
def build_boundary():
    src=ROOT/"data/raw/government/district_nwic_geojson.zip"
    if not src.exists(): return
    with zipfile.ZipFile(src) as z:
        d=json.load(z.open(next(n for n in z.namelist() if n.lower().endswith(".geojson"))))
    matches=[f for f in d["features"] if f["properties"].get("state")=="TN" and f["properties"].get("district","").lower()=="the nilgiris"]
    if len(matches)!=1: raise ValueError("District feature not uniquely identified")
    if "7755" not in str(d.get("crs")): raise ValueError("Unexpected source CRS; review")
    out={"type":"FeatureCollection","crs":d["crs"],"features":matches}
    DISTRICT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"district.geojson";p.write_text(json.dumps(out))
        output=Path(tmp)/"wgs.geojson"
        subprocess.run(["ogr2ogr","-f","GeoJSON","-s_srs","EPSG:7755","-t_srs","EPSG:4326",str(output),str(p)],check=True)
        DISTRICT.write_bytes(output.read_bytes())
def polys(path=DISTRICT):
    if not path.exists():return []
    data=json.loads(path.read_text()); out=[]
    for f in data["features"]:
        g=f["geometry"]
        if g["type"]=="Polygon":out.append(g["coordinates"])
        elif g["type"]=="MultiPolygon":out.extend(g["coordinates"])
    return out
def inring(x,y,ring):
    inside=False
    for a,b in zip(ring,ring[1:]+ring[:1]):
        x1,y1=a[:2];x2,y2=b[:2]
        if (y1>y)!=(y2>y) and x < (x2-x1)*(y-y1)/(y2-y1)+x1:inside=not inside
    return inside
def inpoly(x,y,p):return inring(x,y,p[0]) and not any(inring(x,y,r) for r in p[1:])
def region(lat,lon,unc,ps):
    try:y,x=float(lat),float(lon)
    except (ValueError,TypeError):return "missing_coordinates"
    if not(math.isfinite(y) and math.isfinite(x) and -90<=y<=90 and -180<=x<=180):return "invalid_coordinates"
    if not ps:return "boundary_unavailable"
    inside=any(inpoly(x,y,p) for p in ps)
    if not inside:return "outside_district_point"
    try:u=float(unc)
    except (ValueError,TypeError):return "district_point_uncertainty_missing"
    if not math.isfinite(u) or u<0:return "district_point_uncertainty_invalid"
    # Conservative check: approximate shortest local projected distance to boundary.
    scale_x=111320*math.cos(math.radians(y));scale_y=110574
    best=float("inf")
    for p in ps:
        for ring in p:
            for a,b in zip(ring,ring[1:]+ring[:1]):
                ax,ay=(a[0]-x)*scale_x,(a[1]-y)*scale_y
                bx,by=(b[0]-x)*scale_x,(b[1]-y)*scale_y
                dx,dy=bx-ax,by-ay;den=dx*dx+dy*dy
                t=max(0,min(1,-(ax*dx+ay*dy)/den)) if den else 0
                best=min(best,math.hypot(ax+t*dx,ay+t*dy))
    return "district_point_uncertain_boundary" if u>=best*.98 else "district_inside_reported_uncertainty"
