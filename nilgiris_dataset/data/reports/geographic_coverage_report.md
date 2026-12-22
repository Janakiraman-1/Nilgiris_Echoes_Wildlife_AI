# Geographic coverage — 19 December 2026
## District definition
[G01: NWDP District Boundary (District NWIC GeoJSON)](https://nwdp.nwic.gov.in/dataset/district-boundary). The original archive has 733 features; the only matching feature is TN / The Nilgiris / district code 587. Source EPSG:7755; reprojected to WGS84 EPSG:4326 using GDAL. WGS84 bounding box is approximately longitude 76.2333–77.0148, latitude 11.1856–11.7051. The polygon, not the bbox, decides membership. Reported coordinate uncertainty is compared with an approximate local boundary-distance calculation; it does not prove actual capture location. For a district-level filter, a point outside is flagged even if its uncertainty circle might overlap the district. Never move points or invent coordinates.
## Media locations
| Geographic status | Local wildlife sound | Wildlife photographs |
|---|---:|---:|
| district_inside_reported_uncertainty | 28 | 34 |
| district_point_uncertain_boundary | 4 | 20 |
| district_point_uncertainty_missing | 0 | 2 |
The 20 external ESC-10 controls are **not** Nilgiris observations. Geographic tags indicate reported occurrence location, not species verification or proof of a wild population. Of 88 local media files, 62 are inside the reported uncertainty margin; 24 have boundary uncertainty, 2 have no reported uncertainty. The strict-eligible 60 local media exclude one duplicate audio and one truncated district image. All flagged data remain in raw.

## Occurrence records
| Source | Inside reported uncertainty | Outside district point | Boundary uncertain | Total |
|---|---:|---:|---:|---:|
| R01 NCF plants | 242 | 253 | 0 | 495 |
| R02 NCF mammals | 471 | 3657 | 11 | 4139 |
| Total | 713 | 3910 | 11 | 4634 |

## Nilgiri Biosphere Reserve (NBR)
[G08: Tamil Nadu Forest Department Biosphere Reserve profile](https://forests.tn.gov.in/pages/view/BiosphereReserve); [R08: Nilgiri Protected Planet profile site 900551](https://www.protectedplanet.net/900551?site_pid=900551); [R09: UNESCO Sites Navigator Nilgiri](https://www.unesco.org/en/mab/nilgiri). **No authenticated, licensed reserve polygon was acquired.** R01's publisher describes its source study area in the Nilgiri Biosphere Reserve; these 495 records have the separate status publisher_documented_NBR_not_polygon_checked. R02 records are not all NBR simply because they are Western Ghats records; their NBR status remains unverified. Do not assert exact NBR membership or count all outside-district records as NBR. A licensed NBR polygon is still required to perform the requested secondary-region spatial filter.

## Weather, privacy and scope
IMD grid centers inside district: 3 cells, 731 calendar days (2024 leap year + 2025), 2,193 rainfall records. Grid spacing about 25–28 km, not event/site weather. No join to historical observations was fabricated. Climate units and source dates are retained. Metadata has no verified elevation, habitat or protected-area assignment at individual observations; those layers are future acquisitions. Raw DwC-A/API JSON and media EXIF/source URLs may expose sensitive locations; this archive is private research material, not for public release. Processed wildlife tables omit exact coordinates; any dashboards or published subsets must also suppress sensitive record IDs/links and rare taxa at an appropriate resolution.
