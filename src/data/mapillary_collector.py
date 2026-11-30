"""Intelligent US Mapillary collection with municipal 311 search hints and MacBook-friendly screening.

Reuses existing Mapillary conventions (`scripts/collect_mapillary.py`), quality checks
(`src/preprocessing/quality.py`), and annotation split guards without modifying existing segments.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data.validation import sha256_file
from src.preprocessing.quality import QualityThresholds, assess_image_quality
from src.utils.config import ANNOTATED_DIR, PROJECT_ROOT, RAW_DIR, SPLITS_DIR

API_BASE = "https://graph.mapillary.com/"
MAPILLARY_SEARCH_FIELDS = (
    "id,width,height,is_pano,camera_type,"
    "captured_at,sequence,creator,compass_angle,computed_geometry,make,model"
)
MAPILLARY_URL_FIELDS = "id,thumb_original_url,thumb_2048_url"

MANIFEST_FIELDS = [
    "image_id",
    "filename",
    "longitude",
    "latitude",
    "captured_at",
    "captured_iso",
    "sequence_id",
    "creator",
    "creator_id",
    "compass_angle",
    "distance_from_seed_m",
    "source_url",
    "license",
    "attribution",
    "city",
    "state",
    "width",
    "height",
    "is_pano",
    "camera_type",
    "make",
    "model",
    "discovery_method",
    "hint_id",
    "hint_date",
    "days_from_hint",
    "hint_distance_m",
    "geographic_overlap_flag",
]

# Target US cities with diverse urban + residential road corridors (longitude, latitude)
TARGET_CITIES: list[dict[str, Any]] = [
    {
        "city": "Green Bay",
        "state": "WI",
        "corridors": [
            ("W Mason St & S Military Ave", -88.0628, 44.5136),
            ("Velp Ave & Atkinson Dr", -88.0342, 44.5446),
            ("University Ave & N Baird St", -87.9896, 44.5171),
            ("S Broadway & Mather St", -88.0218, 44.5240),
            ("Oneida St & Lombardi Ave", -88.0664, 44.4997),
            ("Shawano Ave & N Fisk St", -88.0468, 44.5228),
            ("E Walnut St & S Chestnut Ave", -88.0119, 44.5133),
            ("Main St & S Monroe Ave", -88.0190, 44.5176),
            ("Riverside Dr & N Webster Ave", -88.0167, 44.5290),
            ("E Mason St & S Webster Ave", -88.0004, 44.5139),
            ("S Ashland Ave & Elmore St", -88.0310, 44.5075),
            ("Dousman St & N Monroe Ave", -88.0180, 44.5201),
        ],
    },
    {
        "city": "Appleton",
        "state": "WI",
        "corridors": [
            ("W College Ave & N Richmond St", -88.4154, 44.2619),
            ("E Wisconsin Ave & N Meade St", -88.3965, 44.2725),
            ("S Oneida St & E Calumet St", -88.4050, 44.2442),
            ("N Ballard Rd & E Glendale Ave", -88.3742, 44.2870),
            ("W Spencer St & S Bluemound Dr", -88.4520, 44.2543),
            ("W Wisconsin Ave & N Drew St", -88.4280, 44.2632),
            ("S Memorial Dr & E Newberry St", -88.3870, 44.2520),
            ("N Mason St & E Northland Ave", -88.4010, 44.2800),
            ("E Pacific St & S State St", -88.3920, 44.2560),
            ("W Prospect Ave & N Morrison St", -88.4060, 44.2680),
            ("S Lawe St & E Franklin St", -88.3985, 44.2500),
        ],
    },
    {
        "city": "Milwaukee",
        "state": "WI",
        "corridors": [
            ("W Wisconsin Ave & N 27th St", -87.9476, 43.0389),
            ("W North Ave & N Fond du Lac Ave", -87.9403, 43.0604),
            ("S 16th St & W National Ave", -87.9329, 43.0229),
            ("E Capitol Dr & N Holton St", -87.9050, 43.0897),
            ("W Oklahoma Ave & S 27th St", -87.9475, 42.9885),
            ("N Martin Luther King Jr Dr & W Locust St", -87.9154, 43.0715),
            ("W Vliet St & N 35th St", -87.9548, 43.0505),
            ("W Center St & N Teutonia Ave", -87.9307, 43.0760),
            ("S Kinnickinnic Ave & E Lincoln Ave", -87.8964, 43.0126),
            ("W Greenfield Ave & S Layton Blvd", -87.9345, 43.0157),
            ("N 76th St & W Capitol Dr", -87.9872, 43.0898),
            ("W Burleigh St & N 60th St", -87.9733, 43.0795),
        ],
    },
    {
        "city": "Madison",
        "state": "WI",
        "corridors": [
            ("E Washington Ave & N First St", -89.3635, 43.0906),
            ("University Ave & N Midvale Blvd", -89.4518, 43.0672),
            ("S Park St & W Badger Rd", -89.3941, 43.0418),
            ("Monona Dr & Pflaum Rd", -89.3270, 43.0471),
            ("N Sherman Ave & Aberg Ave", -89.3649, 43.1127),
            ("E Johnson St & N Baldwin St", -89.3755, 43.0847),
            ("Williamson St & S Few St", -89.3660, 43.0790),
            ("Atwood Ave & Walter St", -89.3400, 43.0768),
            ("W Washington Ave & S Mills St", -89.4050, 43.0685),
            ("S Stoughton Rd & E Broadway", -89.3315, 43.0628),
            ("Lien Rd & Independence Ln", -89.3135, 43.1210),
        ],
    },
    {
        "city": "Chicago",
        "state": "IL",
        "corridors": [
            ("W Western Ave & W Belmont Ave", -87.6879, 41.9394),
            ("S Halsted St & W 79th St", -87.6440, 41.7506),
            ("W Division St & N Pulaski Rd", -87.7263, 41.9027),
            ("S Stony Island Ave & E 71st St", -87.5861, 41.7661),
            ("W Cermak Rd & S Kedzie Ave", -87.7052, 41.8518),
            ("N Clark St & W Lawrence Ave", -87.6673, 41.9690),
            ("W 63rd St & S Ashland Ave", -87.6642, 41.7795),
            ("N Damen Ave & W Fullerton Ave", -87.6778, 41.9251),
            ("W Chicago Ave & N Cicero Ave", -87.7458, 41.8949),
            ("S Cottage Grove Ave & E 63rd St", -87.6061, 41.7803),
        ],
    },
    {
        "city": "Detroit",
        "state": "MI",
        "corridors": [
            ("Woodward Ave & W Grand Blvd", -83.0736, 42.3693),
            ("Gratiot Ave & Conner St", -82.9922, 42.3941),
            ("Michigan Ave & Livernois Ave", -83.1208, 42.3303),
            ("W 7 Mile Rd & Schaefer Hwy", -83.1782, 42.4310),
            ("Mack Ave & E Warren Ave", -82.9635, 42.3826),
            ("W Vernor Hwy & Junction St", -83.1056, 42.3177),
            ("E Jefferson Ave & Alter Rd", -82.9502, 42.3712),
            ("Grand River Ave & Greenfield Rd", -83.1977, 42.3853),
            ("W McNichols Rd & Livernois Ave", -83.1415, 42.4170),
            ("E 8 Mile Rd & Van Dyke Ave", -83.0218, 42.4487),
            ("Fort St & Schaefer Hwy", -83.1516, 42.2810),
            ("Joy Rd & Wyoming Ave", -83.1592, 42.3578),
        ],
    },
    {
        "city": "Grand Rapids",
        "state": "MI",
        "corridors": [
            ("Division Ave S & Wealthy St SE", -85.6678, 42.9554),
            ("Fulton St W & Lane Ave SW", -85.6948, 42.9632),
            ("Leonard St NW & Alpine Ave NW", -85.6876, 42.9852),
            ("28th St SE & Kalamazoo Ave SE", -85.6275, 42.9128),
            ("Michigan St NE & Fuller Ave NE", -85.6377, 42.9701),
            ("Burton St SW & Clyde Park Ave SW", -85.6933, 42.9340),
            ("Hall St SE & Eastern Ave SE", -85.6412, 42.9471),
            ("Bridge St NW & Stocking Ave NW", -85.6823, 42.9705),
            ("Franklin St SE & Sigsbee St SE", -85.6500, 42.9502),
            ("Plainfield Ave NE & Leonard St NE", -85.6567, 42.9859),
            ("Grandville Ave SW & Clyde Park Ave SW", -85.6929, 42.9247),
        ],
    },
    {
        "city": "Cleveland",
        "state": "OH",
        "corridors": [
            ("Euclid Ave & E 105th St", -81.6143, 41.5034),
            ("Lorain Ave & W 65th St", -81.7302, 41.4776),
            ("St Clair Ave NE & E 79th St", -81.6331, 41.5297),
            ("Detroit Ave & W 85th St", -81.7426, 41.4847),
            ("Kinsman Rd & E 116th St", -81.6033, 41.4743),
            ("Pearl Rd & Memphis Ave", -81.7073, 41.4342),
            ("Superior Ave & E 55th St", -81.6512, 41.5112),
            ("Broadway Ave & E 55th St", -81.6487, 41.4705),
            ("Harvard Ave & E 93rd St", -81.6214, 41.4488),
            ("W 25th St & Clark Ave", -81.7016, 41.4741),
        ],
    },
    {
        "city": "Minneapolis",
        "state": "MN",
        "corridors": [
            ("E Lake St & Chicago Ave", -93.2625, 44.9483),
            ("W Broadway Ave & Penn Ave N", -93.3082, 45.0028),
            ("Central Ave NE & Lowry Ave NE", -93.2474, 45.0131),
            ("Lyndale Ave S & W 38th St", -93.2882, 44.9340),
            ("Franklin Ave E & Cedar Ave S", -93.2471, 44.9628),
            ("Nicollet Ave & E 26th St", -93.2778, 44.9554),
        ],
    },
    {
        "city": "Pittsburgh",
        "state": "PA",
        "corridors": [
            ("Liberty Ave & Baum Blvd", -79.9462, 40.4573),
            ("Penn Ave & N Negley Ave", -79.9277, 40.4649),
            ("E Carson St & S 18th St", -79.9803, 40.4287),
            ("W Liberty Ave & Potomac Ave", -80.0321, 40.3973),
            ("Forbes Ave & Murray Ave", -79.9234, 40.4383),
            ("Perrysville Ave & N Charles St", -80.0110, 40.4670),
            ("Butler St & 44th St", -79.9565, 40.4722),
            ("Centre Ave & Dinwiddie St", -79.9626, 40.4502),
            ("Brownsville Rd & Saw Mill Run Blvd", -79.9890, 40.4035),
            ("Murray Ave & Forward Ave", -79.9221, 40.4327),
            ("N Highland Ave & Baum Blvd", -79.9312, 40.4577),
            ("Banksville Rd & Saw Mill Run Blvd", -80.0315, 40.4120),
        ],
    },
    {
        "city": "Buffalo",
        "state": "NY",
        "corridors": [
            ("Main St & E Utica St", -78.8675, 42.9125),
            ("Elmwood Ave & Hertel Ave", -78.8764, 42.9477),
            ("Broadway & Bailey Ave", -78.8147, 42.8938),
            ("Delaware Ave & W Ferry St", -78.8726, 42.9154),
            ("Genesee St & Walden Ave", -78.8211, 42.9059),
            ("Abbott Rd & South Park Ave", -78.8240, 42.8511),
            ("Seneca St & Smith St", -78.8529, 42.8826),
            ("Grant St & W Ferry St", -78.8800, 42.9153),
            ("William St & Walden Ave", -78.8125, 42.8936),
            ("Fillmore Ave & E Delavan Ave", -78.8384, 42.9271),
            ("Niagara St & W Ferry St", -78.8880, 42.9150),
            ("E Ferry St & Fillmore Ave", -78.8378, 42.9152),
        ],
    },
    {
        "city": "Indianapolis",
        "state": "IN",
        "corridors": [
            ("E Washington St & N Rural St", -86.1157, 39.7685),
            ("N Meridian St & E 38th St", -86.1569, 39.8253),
            ("W 16th St & N Tibbs Ave", -86.2165, 39.7885),
            ("Massachusetts Ave & N College Ave", -86.1460, 39.7764),
            ("S Madison Ave & E Raymond St", -86.1489, 39.7376),
            ("E 10th St & N Emerson Ave", -86.0830, 39.7812),
            ("N College Ave & E 52nd St", -86.1452, 39.8456),
            ("E 38th St & N Sherman Dr", -86.1077, 39.8249),
            ("W Michigan St & N Belmont Ave", -86.1899, 39.7726),
            ("Prospect St & S East St", -86.1420, 39.7540),
            ("W Morris St & S Harding St", -86.1870, 39.7510),
            ("N Keystone Ave & E 42nd St", -86.1150, 39.8343),
        ],
    },
]


def load_env_token(key_name: str = "MAPILLARY_TOKEN") -> str:
    """Safely load token from environment or .env without printing or committing secrets."""
    val = os.getenv(key_name, "").strip()
    if val:
        return val
    env_p = PROJECT_ROOT / ".env"
    if env_p.is_file():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == key_name:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned and cleaned != "your_token_here":
                    return cleaned
    raise RuntimeError(f"Missing {key_name} in environment or .env")


def make_http_session(token: Optional[str] = None) -> requests.Session:
    session = requests.Session()
    if token:
        session.headers.update({"Authorization": f"OAuth {token}"})
    retry = Retry(total=3, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371000.0 * 2.0 * math.asin(min(1.0, math.sqrt(h)))


def _parse_iso_to_utc(val: Any) -> Optional[dt.datetime]:
    if val in (None, ""):
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        if ts > 1e12:
            ts /= 1000.0
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
    s = str(val).strip()
    if s.isdigit():
        ts = float(s)
        if ts > 1e12:
            ts /= 1000.0
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def fetch_municipal_pothole_hints(cache_path: Path, *, refresh: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Fetch geocoded municipal 311 pothole complaints & deteriorated pavement hints across US cities."""
    if cache_path.is_file() and not refresh:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    sess = make_http_session()
    hints_by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)

    city_centers = {
        f"{c['city']}, {c['state']}": (
            sum(lon for _, lon, _ in c["corridors"]) / len(c["corridors"]),
            sum(lat for _, _, lat in c["corridors"]) / len(c["corridors"]),
        )
        for c in TARGET_CITIES
    }

    def _add(city: str, state: str, hid: str, lon: float, lat: float, date_str: str, label: str, source: str) -> None:
        if not (24.0 <= lat <= 50.0 and -125.0 <= lon <= -66.0):
            return
        center = city_centers.get(f"{city}, {state}")
        if center is not None:
            clon, clat = center
            if abs(lat - clat) > 0.65 or abs(lon - clon) > 0.90:
                return
        hints_by_city[f"{city}, {state}"].append({
            "hint_id": str(hid),
            "city": city,
            "state": state,
            "longitude": round(float(lon), 6),
            "latitude": round(float(lat), 6),
            "hint_date": date_str[:10] if date_str else "",
            "label": label[:120],
            "discovery_method": source,
        })

    # 1. Chicago 311 Pothole Complaints (Socrata) — sample across recent spring/summer/autumn complaints
    try:
        r = sess.get(
            "https://data.cityofchicago.org/resource/v6vf-nfxy.json",
            params={
                "$where": "sr_type LIKE '%Pothole%' AND latitude IS NOT NULL AND created_date >= '2023-03-01T00:00:00'",
                "$select": "sr_number,sr_type,created_date,street_address,latitude,longitude",
                "$order": "created_date DESC",
                "$limit": 250,
            },
            timeout=15,
        )
        if r.ok:
            for row in r.json():
                try:
                    _add(
                        "Chicago", "IL", row.get("sr_number", ""),
                        float(row["longitude"]), float(row["latitude"]),
                        str(row.get("created_date", "")),
                        row.get("street_address", "Chicago 311 pothole"),
                        "chicago_311_pothole",
                    )
                except (KeyError, TypeError, ValueError):
                    continue
    except Exception as exc:
        print(f"[Hints] Chicago 311 warning: {exc}")

    # 2. Detroit Improve Detroit Pothole Issues (ArcGIS FeatureServer)
    try:
        r = sess.get(
            "https://services2.arcgis.com/qvkbeam7Wirps6zC/arcgis/rest/services/improve_detroit/FeatureServer/0/query",
            params={
                "where": "request_type LIKE '%Pothole%' AND latitude IS NOT NULL",
                "outFields": "issue_id,request_type,created_at,latitude,longitude,address",
                "orderByFields": "created_at DESC",
                "outSR": "4326",
                "resultRecordCount": 200,
                "f": "json",
            },
            timeout=15,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                lon = a.get("longitude") or g.get("x")
                lat = a.get("latitude") or g.get("y")
                dt_obj = _parse_iso_to_utc(a.get("created_at"))
                if lon is not None and lat is not None:
                    _add(
                        "Detroit", "MI", str(a.get("issue_id", "")),
                        float(lon), float(lat),
                        dt_obj.strftime("%Y-%m-%d") if dt_obj else "",
                        str(a.get("address", "Improve Detroit pothole")),
                        "detroit_improve_311",
                    )
    except Exception as exc:
        print(f"[Hints] Detroit 311 warning: {exc}")

    # 3. Cleveland 311 Service Requests (ArcGIS FeatureServer)
    try:
        r = sess.get(
            "https://services3.arcgis.com/dty2kHktVXHrqO8i/arcgis/rest/services/Data_311/FeatureServer/0/query",
            params={
                "where": "service_name LIKE '%Pothole%'",
                "outFields": "service_request_id,service_name,requested_datetime,lat,long,address",
                "outSR": "4326",
                "resultRecordCount": 200,
                "f": "json",
            },
            timeout=15,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                lon = a.get("long") or g.get("x")
                lat = a.get("lat") or g.get("y")
                dt_obj = _parse_iso_to_utc(a.get("requested_datetime"))
                if lon is not None and lat is not None:
                    _add(
                        "Cleveland", "OH", str(a.get("service_request_id", "")),
                        float(lon), float(lat),
                        dt_obj.strftime("%Y-%m-%d") if dt_obj else "",
                        str(a.get("address", "Cleveland 311 pothole")),
                        "cleveland_311",
                    )
    except Exception as exc:
        print(f"[Hints] Cleveland 311 warning: {exc}")

    # 4. Minneapolis 311 Potholes + Low-PCI Pavement Segments (ArcGIS FeatureServer)
    for year in ("2025", "2024"):
        try:
            r = sess.get(
                f"https://services.arcgis.com/afSMGVsC7QlRK1kZ/arcgis/rest/services/Public_311_{year}/FeatureServer/0/query",
                params={
                    "where": "TYPENAME LIKE '%Pothole%' OR TITLE LIKE '%Pothole%'",
                    "outFields": "CASEID,TYPENAME,OPENEDDATETIME",
                    "outSR": "4326",
                    "resultRecordCount": 120,
                    "f": "json",
                },
                timeout=15,
            )
            if r.ok:
                for feat in r.json().get("features", []):
                    a = feat.get("attributes") or {}
                    g = feat.get("geometry") or {}
                    if g.get("x") is not None and g.get("y") is not None:
                        dt_obj = _parse_iso_to_utc(a.get("OPENEDDATETIME"))
                        _add(
                            "Minneapolis", "MN", str(a.get("CASEID", "")),
                            float(g["x"]), float(g["y"]),
                            dt_obj.strftime("%Y-%m-%d") if dt_obj else "",
                            str(a.get("TYPENAME", "Minneapolis 311 pothole")),
                            f"minneapolis_311_{year}",
                        )
        except Exception as exc:
            print(f"[Hints] Minneapolis 311 {year} warning: {exc}")

    try:
        r = sess.get(
            "https://services.arcgis.com/afSMGVsC7QlRK1kZ/arcgis/rest/services/PWStreetPavementMgmt/FeatureServer/0/query",
            params={
                "where": "PCI_BRANCH_AVG IS NOT NULL AND PCI_BRANCH_AVG < 55",
                "outFields": "OBJECTID,STREET_O_NAME_1,PCI_BRANCH_AVG,PAVEMENT",
                "outSR": "4326",
                "resultRecordCount": 80,
                "f": "json",
            },
            timeout=15,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                paths = (feat.get("geometry") or {}).get("paths") or []
                if paths and paths[0]:
                    mid = paths[0][len(paths[0]) // 2]
                    _add(
                        "Minneapolis", "MN", f"pci_{a.get('OBJECTID', '')}",
                        float(mid[0]), float(mid[1]), "",
                        f"{a.get('STREET_O_NAME_1', '')} (PCI={a.get('PCI_BRANCH_AVG')})",
                        "minneapolis_low_pci_pavement",
                    )
    except Exception as exc:
        print(f"[Hints] Minneapolis pavement warning: {exc}")

    # 5. Buffalo 311 (Socrata ha7c-7gjq or q7ua-agfg fallback)
    for ds_id in ("ha7c-7gjq", "q7ua-agfg"):
        try:
            r = sess.get(
                f"https://data.buffalony.gov/resource/{ds_id}.json",
                params={"$q": "Pothole", "$limit": 120},
                timeout=12,
            )
            if r.ok and isinstance(r.json(), list) and r.json():
                added_buf = 0
                for idx, row in enumerate(r.json()):
                    lat = row.get("latitude")
                    lon = row.get("longitude")
                    if not (lat and lon):
                        loc = row.get("location") or {}
                        if isinstance(loc, dict) and loc.get("coordinates"):
                            lon, lat = loc["coordinates"][:2]
                    if lat and lon:
                        _add(
                            "Buffalo", "NY", str(row.get("case_reference") or row.get("objectid") or f"buf_{idx}"),
                            float(lon), float(lat),
                            str(row.get("open_date") or row.get("createddate") or ""),
                            str(row.get("type") or row.get("reason") or "Buffalo 311 pothole"),
                            "buffalo_311",
                        )
                        added_buf += 1
                if added_buf:
                    break
        except Exception:
            continue

    # 6. Always enrich every target city with diverse urban & residential arterial street corridors
    #    (ensuring full 12-city coverage even where municipal 311 lacks public geocoding).
    for c_entry in TARGET_CITIES:
        city, state = c_entry["city"], c_entry["state"]
        for idx, (label, lon, lat) in enumerate(c_entry["corridors"]):
            _add(
                city, state, f"corridor_{city.lower().replace(' ', '_')}_{idx:02d}",
                lon, lat, "", label, "curated_urban_residential_corridor",
            )

    sess.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(hints_by_city), indent=2), encoding="utf-8")
    tmp.replace(cache_path)
    return dict(hints_by_city)


def load_existing_mapillary_state(session: Optional[requests.Session] = None) -> dict[str, Any]:
    """Inspect existing Mapillary segments (001-003), annotations.csv, and splits for strict dedup & isolation."""
    existing_ids: set[str] = set()
    existing_dhashes: dict[str, int] = {}
    existing_sha256: set[str] = set()
    val_test_sequences: set[str] = set()
    existing_coords: list[tuple[str, float, float]] = []

    for seg in ("segment_001", "segment_002", "segment_003"):
        img_dir = RAW_DIR / "mapillary" / seg / "images"
        if img_dir.is_dir():
            for p in img_dir.glob("*.jpg"):
                existing_ids.add(p.stem)
                try:
                    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if gray is not None:
                        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
                        diff = small[:, 1:] > small[:, :-1]
                        val = 0
                        for bit in diff.flatten():
                            val = (val << 1) | int(bool(bit))
                        existing_dhashes[p.stem] = val
                    existing_sha256.add(sha256_file(p))
                except Exception:
                    pass

    ann_csv = ANNOTATED_DIR / "mapillary" / "metadata" / "annotations.csv"
    if ann_csv.is_file():
        with ann_csv.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                iid = (row.get("image_id") or "").strip()
                raw_id = iid.removeprefix("mapillary_").removeprefix("mly_")
                if raw_id:
                    existing_ids.add(raw_id)
                seq = (row.get("sequence_id") or "").strip()
                sp = (row.get("split") or "").strip().lower()
                if seq and sp in {"val", "test"}:
                    val_test_sequences.add(seq)

    # Also check detector_splits.json for any mapillary entries in val/test
    splits_p = SPLITS_DIR / "detector_splits.json"
    if splits_p.is_file():
        try:
            sp_doc = json.loads(splits_p.read_text(encoding="utf-8"))
            for sp_name in ("val", "test"):
                for item in sp_doc.get(sp_name, []):
                    if str(item).startswith("mapillary_"):
                        raw_id = str(item).split("_tile")[0].removeprefix("mapillary_")
                        existing_ids.add(raw_id)
        except Exception:
            pass

    # Cache coordinates of existing Green Bay segments (segment_001..003) for geographic overlap guard
    coord_cache = RAW_DIR / "mapillary" / "segment_004" / "existing_segments_coords_cache.json"
    if coord_cache.is_file():
        try:
            existing_coords = [tuple(x) for x in json.loads(coord_cache.read_text(encoding="utf-8"))]
        except Exception:
            existing_coords = []
    elif session is not None and existing_ids:
        sample_ids = sorted(existing_ids)[:60]
        for mid in sample_ids:
            try:
                r = session.get(
                    f"{API_BASE}{mid}",
                    params={"fields": "id,computed_geometry,sequence"},
                    timeout=10,
                )
                if r.ok:
                    d = r.json()
                    if d.get("computed_geometry"):
                        c = (d.get("computed_geometry") or {}).get("coordinates")
                        if isinstance(c, list) and len(c) >= 2:
                            existing_coords.append((mid, float(c[0]), float(c[1])))
            except Exception:
                continue
        if existing_coords:
            coord_cache.parent.mkdir(parents=True, exist_ok=True)
            coord_cache.write_text(json.dumps(existing_coords, indent=2), encoding="utf-8")

    return {
        "existing_ids": existing_ids,
        "existing_dhashes": existing_dhashes,
        "existing_sha256": existing_sha256,
        "val_test_sequences": val_test_sequences,
        "existing_coords": existing_coords,
    }


def _passes_metadata_filter(
    item: dict[str, Any],
    *,
    existing_ids: set[str],
    val_test_sequences: set[str],
    existing_coords: list[tuple[str, float, float]],
) -> tuple[bool, str, dict[str, Any]]:
    img_id = str(item.get("id") or "")
    if not img_id:
        return False, "missing_id", {}
    if img_id in existing_ids:
        return False, "duplicate_existing_id", {}
    seq = str(item.get("sequence") or "")
    if seq and seq in val_test_sequences:
        return False, "val_test_sequence_overlap", {}
    if item.get("is_pano") is True:
        return False, "panoramic_image", {}
    cam = str(item.get("camera_type") or "").lower()
    if cam in {"equirectangular", "spherical"}:
        return False, f"camera_type:{cam}", {}

    w = int(item.get("width") or 0)
    h = int(item.get("height") or 0)
    if w < 1024 or h < 720:
        return False, "low_resolution_meta", {}
    ar = w / max(1, h)
    if ar < 1.05 or ar > 2.35:
        return False, "unusual_aspect_ratio", {}

    coords = (item.get("computed_geometry") or {}).get("coordinates")
    if not isinstance(coords, list) or len(coords) < 2:
        return False, "missing_coordinates", {}
    lon, lat = float(coords[0]), float(coords[1])
    if not (24.0 <= lat <= 50.0 and -125.0 <= lon <= -66.0):
        return False, "outside_us_bounds", {}

    cap_dt = _parse_iso_to_utc(item.get("captured_at"))
    if cap_dt is None:
        return False, "missing_captured_at", {}
    # Prefer spring, summer, autumn (March–November) and recent years (2018+)
    if cap_dt.month not in {3, 4, 5, 6, 7, 8, 9, 10, 11}:
        return False, f"winter_month:{cap_dt.month}", {}
    if cap_dt.year < 2018:
        return False, f"too_old:{cap_dt.year}", {}

    # Approximate local solar hour from UTC + longitude
    solar_hour = (cap_dt.hour + cap_dt.minute / 60.0 + lon / 15.0) % 24.0
    if not (7.5 <= solar_hour <= 19.0):
        return False, f"non_daylight_solar_hour:{solar_hour:.1f}", {}

    # Geographic proximity check against existing segment_001..003 coords
    near_existing = any(haversine_m(lon, lat, elon, elat) < 200.0 for _, elon, elat in existing_coords)

    return True, "", {
        "image_id": img_id,
        "longitude": lon,
        "latitude": lat,
        "captured_dt": cap_dt,
        "sequence_id": seq,
        "width": w,
        "height": h,
        "camera_type": cam,
        "near_existing_segment": near_existing,
    }


def screen_road_image(image_path: Path) -> dict[str, Any]:
    """Fast MacBook CV quality, road-visibility, wetness/glare, snow, and pavement-distress screening."""
    q = assess_image_quality(image_path)
    if not q.valid_image and "corrupt_image" in q.flags:
        return {
            "usable": False,
            "reject_reason": "corrupt_image",
            "quality_flags": q.flags,
            "laplacian_var": 0.0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "dhash_int": 0,
            "dhash_hex": "",
            "road_visible_score": 0.0,
            "wet_glare_score": 0.0,
            "snow_white_ratio": 0.0,
            "pavement_distress_score": 0.0,
        }

    bgr = cv2.imread(str(image_path))
    ih, iw = bgr.shape[:2]
    # Downscale to max 960w for ultra-fast, low-memory MacBook CV screening
    scale = min(1.0, 960.0 / max(1, iw))
    small = cv2.resize(bgr, (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Lower road band (y = 52%..92%, x = 8%..92%) avoids hood/sky/sidewalks
    ry1, ry2 = int(sh * 0.52), int(sh * 0.92)
    rx1, rx2 = int(sw * 0.08), int(sw * 0.92)
    road_gray = gray[ry1:ry2, rx1:rx2]
    road_hsv = hsv[ry1:ry2, rx1:rx2]

    road_lap = float(cv2.Laplacian(road_gray, cv2.CV_64F).var())
    road_bright = float(np.mean(road_gray))
    road_std = float(np.std(road_gray))

    # Detect non-road obstruction / vegetation / indoor / hood-dominated frames
    # Asphalt tends to have low color saturation in the center-lower road band
    road_sat_mean = float(np.mean(road_hsv[:, :, 1]))
    road_asphalt_frac = float(np.mean((road_hsv[:, :, 1] < 65) & (road_hsv[:, :, 2] > 30) & (road_hsv[:, :, 2] < 225)))

    # Glare / wet specular reflection check: bright sharp highlights or mirror-like contrast spikes
    specular_frac = float(np.mean((road_hsv[:, :, 2] > 235) & (road_hsv[:, :, 1] < 40)))
    dark_wet_sheen = float(np.mean((road_hsv[:, :, 2] < 55) & (road_hsv[:, :, 1] < 50)))
    # Snow / whiteout check: widespread very bright low-saturation pixels in lower road
    snow_frac = float(np.mean((road_hsv[:, :, 2] > 215) & (road_hsv[:, :, 1] < 30)))

    # Pavement distress texture score (morphological blackhat energy -> dark/rough cavities & cracks)
    blur_r = cv2.GaussianBlur(road_gray, (5, 5), 0)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 17))
    bh = cv2.morphologyEx(blur_r, cv2.MORPH_BLACKHAT, se)
    distress_score = float(np.percentile(bh, 98.5) * 0.6 + np.mean(bh > 18) * 100.0)

    flags = list(q.flags)
    hard_rejects: list[str] = []

    if road_lap < 75.0 or q.laplacian_var < 95.0:
        flags.append("blurry_road")
        hard_rejects.append("blurry_road")
    if road_bright < 32.0 or q.brightness_mean < 32.0:
        flags.append("excessively_dark")
        hard_rejects.append("excessively_dark")
    if road_bright > 225.0 or specular_frac > 0.22:
        flags.append("severe_glare_overexposed")
        hard_rejects.append("severe_glare_overexposed")
    if snow_frac > 0.30:
        flags.append("possible_snow_glare")
        hard_rejects.append("possible_snow_glare")
    if road_asphalt_frac < 0.35 or road_sat_mean > 85.0:
        flags.append("insufficient_road_visibility")
        hard_rejects.append("insufficient_road_visibility")
    if specular_frac > 0.08 or (dark_wet_sheen > 0.25 and road_std > 48.0):
        flags.append("possible_wet_or_reflection")

    flags = sorted(set(flags))
    return {
        "usable": len(hard_rejects) == 0,
        "reject_reason": ";".join(hard_rejects),
        "quality_flags": flags,
        "laplacian_var": round(q.laplacian_var, 2),
        "road_laplacian_var": round(road_lap, 2),
        "brightness_mean": round(q.brightness_mean, 2),
        "road_brightness_mean": round(road_bright, 2),
        "contrast_std": round(q.contrast_std, 2),
        "dhash_int": q.dhash_int,
        "dhash_hex": q.dhash_hex,
        "road_visible_score": round(road_asphalt_frac, 3),
        "wet_glare_score": round(specular_frac, 4),
        "snow_white_ratio": round(snow_frac, 4),
        "pavement_distress_score": round(distress_score, 2),
    }


def discover_and_download_segment(
    *,
    output_dir: Path,
    target_count: int = 500,
    hints_refresh: bool = False,
    city_weights: Optional[dict[str, float]] = None,
    max_per_sequence: int = 6,
    min_seq_spacing_m: float = 25.0,
    min_seq_time_s: float = 4.0,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Discover, filter, download, and screen US Mapillary road images into `output_dir`."""
    token = load_env_token("MAPILLARY_TOKEN")
    session = make_http_session(token)
    _tls = threading.local()

    def _thread_session() -> requests.Session:
        s = getattr(_tls, "session", None)
        if s is None:
            s = make_http_session(token)
            _tls.session = s
        return s
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    hints_cache = output_dir / "municipal_hints_cache.json"
    hints_by_city = fetch_municipal_pothole_hints(hints_cache, refresh=hints_refresh)

    state = load_existing_mapillary_state(session)
    existing_ids: set[str] = set(state["existing_ids"])
    existing_dhashes: dict[str, int] = dict(state["existing_dhashes"])
    existing_sha256: set[str] = set(state["existing_sha256"])
    val_test_sequences: set[str] = set(state["val_test_sequences"])
    existing_coords: list[tuple[str, float, float]] = list(state["existing_coords"])

    # Also load already-downloaded segment_004 manifest for seamless resumability!
    manifest_path = output_dir / "manifest.csv"
    existing_seg4_rows: dict[str, dict[str, Any]] = {}
    seq_kept_points: dict[str, list[tuple[float, float, dt.datetime]]] = defaultdict(list)
    city_kept_counts: Counter[str] = Counter()

    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                iid = (row.get("image_id") or "").strip()
                if not iid:
                    continue
                if (images_dir / f"{iid}.jpg").is_file():
                    existing_seg4_rows[iid] = row
                    existing_ids.add(iid)
                    seq = row.get("sequence_id", "")
                    if seq and row.get("longitude") and row.get("latitude"):
                        cdt = _parse_iso_to_utc(row.get("captured_at")) or dt.datetime.now(dt.timezone.utc)
                        seq_kept_points[seq].append((float(row["longitude"]), float(row["latitude"]), cdt))
                    if row.get("city"):
                        city_kept_counts[f"{row['city']}, {row.get('state', '')}"] += 1
                    try:
                        existing_sha256.add(sha256_file(images_dir / f"{iid}.jpg"))
                        gray = cv2.imread(str(images_dir / f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
                        if gray is not None:
                            small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
                            diff = small[:, 1:] > small[:, :-1]
                            val = 0
                            for bit in diff.flatten():
                                val = (val << 1) | int(bool(bit))
                            existing_dhashes[iid] = val
                    except Exception:
                        pass

    already_have = len(existing_seg4_rows)
    if already_have >= target_count:
        session.close()
        return {
            "status": "already_at_target",
            "downloaded_total": already_have,
            "target_count": target_count,
        }

    stats: Counter[str] = Counter()
    stats["existing_segment_004_before_run"] = already_have

    # Round-robin across cities, prioritizing 311 pothole complaints first, then corridors
    city_queues: dict[str, list[dict[str, Any]]] = {}
    rng = random.Random(42)
    for city_key, hint_list in hints_by_city.items():
        complaints = [h for h in hint_list if "corridor" not in h["discovery_method"]]
        corridors = [h for h in hint_list if "corridor" in h["discovery_method"]]
        rng.shuffle(complaints)
        rng.shuffle(corridors)
        # Interleave 311 complaints and corridors, 311 first
        city_queues[city_key] = complaints[:24] + corridors

    # Discover candidate images per city proportionally to city_weights
    ordered_cities = sorted(city_queues.keys())
    city_target_share: dict[str, int] = {}
    total_w = sum((city_weights or {}).get(c, 1.0) for c in ordered_cities)
    needed = target_count - already_have
    for c in ordered_cities:
        w = (city_weights or {}).get(c, 1.0)
        city_target_share[c] = max(15, int(math.ceil(target_count * (w / max(1e-6, total_w)) * 1.8)))

    candidates_by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_candidate_ids: set[str] = set(existing_ids)

    # Search Mapillary Graph API bboxes around each hint in parallel across cities
    print(f"[Collector] Querying Mapillary Graph API across {len(ordered_cities)} cities...", flush=True)
    max_hints_round = min(40, max((len(q) for q in city_queues.values()), default=0))
    dlon, dlat = 0.0040, 0.0028  # ~650m x 600m bbox (within Mapillary 0.01 deg^2 limit)

    def _query_bbox(city_key: str, hint: dict[str, Any]) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        lon, lat = hint["longitude"], hint["latitude"]
        bbox_str = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"
        try:
            resp = _thread_session().get(
                f"{API_BASE}images",
                params={
                    "bbox": bbox_str,
                    "is_pano": "false",
                    "fields": MAPILLARY_SEARCH_FIELDS,
                    "limit": 100,
                },
                timeout=15,
            )
            if not resp.ok:
                return city_key, hint, []
            return city_key, hint, resp.json().get("data", [])
        except Exception:
            return city_key, hint, []

    for round_idx in range(max_hints_round):
        active_cities = [
            c for c in ordered_cities
            if round_idx < len(city_queues[c])
            and (len(candidates_by_city[c]) + city_kept_counts[c]) < city_target_share[c]
        ]
        if not active_cities:
            break
        with ThreadPoolExecutor(max_workers=min(6, len(active_cities))) as qpool:
            qfuts = [qpool.submit(_query_bbox, c, city_queues[c][round_idx]) for c in active_cities]
            round_results = [f.result() for f in as_completed(qfuts)]

        for city_key, hint, items in round_results:
            if not items:
                stats["api_empty_or_error"] += 1
                continue
            lon, lat = hint["longitude"], hint["latitude"]
            stats["discovered_api_records"] += len(items)
            hint_dt = _parse_iso_to_utc(hint.get("hint_date")) if hint.get("hint_date") else None
            scored_items: list[tuple[tuple, dict[str, Any], dict[str, Any]]] = []
            for item in items:
                iid = str(item.get("id") or "")
                if iid in seen_candidate_ids:
                    stats["skipped_duplicate_id"] += 1
                    continue
                ok, reason, parsed = _passes_metadata_filter(
                    item,
                    existing_ids=seen_candidate_ids,
                    val_test_sequences=val_test_sequences,
                    existing_coords=existing_coords,
                )
                if not ok:
                    stats[f"meta_filtered:{reason}"] += 1
                    continue
                dist_m = haversine_m(lon, lat, parsed["longitude"], parsed["latitude"])
                cap_dt: dt.datetime = parsed["captured_dt"]
                days_from_hint: Optional[int] = None
                temporal_penalty = 365
                if hint_dt is not None:
                    days_from_hint = (cap_dt.date() - hint_dt.date()).days
                    if -30 <= days_from_hint <= 180:
                        temporal_penalty = abs(days_from_hint)
                    else:
                        temporal_penalty = 200 + min(500, abs(days_from_hint) // 4)
                res_bonus = -min(4000, parsed["width"])
                year_bonus = -cap_dt.year
                priority = (
                    1 if parsed["near_existing_segment"] else 0,
                    temporal_penalty,
                    year_bonus,
                    res_bonus,
                    dist_m,
                )
                parsed["hint"] = hint
                parsed["hint_distance_m"] = round(dist_m, 1)
                parsed["days_from_hint"] = days_from_hint
                scored_items.append((priority, item, parsed))

            scored_items.sort(key=lambda x: x[0])
            for _, item, parsed in scored_items:
                seq = parsed["sequence_id"]
                if seq and len(seq_kept_points[seq]) >= max_per_sequence:
                    stats["skipped_sequence_cap"] += 1
                    continue
                if seq:
                    too_close = any(
                        haversine_m(parsed["longitude"], parsed["latitude"], plon, plat) < min_seq_spacing_m
                        or abs((parsed["captured_dt"] - pdt).total_seconds()) < min_seq_time_s
                        for plon, plat, pdt in seq_kept_points[seq]
                    )
                    if too_close:
                        stats["skipped_adjacent_sequence_frame"] += 1
                        continue

                seen_candidate_ids.add(parsed["image_id"])
                if seq:
                    seq_kept_points[seq].append((parsed["longitude"], parsed["latitude"], parsed["captured_dt"]))
                candidates_by_city[city_key].append({"raw": item, "parsed": parsed})
        print(
            f"[Collector] Discovery round {round_idx+1}/{max_hints_round}: "
            f"discovered={stats['discovered_api_records']}, queued={sum(len(v) for v in candidates_by_city.values())}",
            flush=True,
        )

    # Interleave round-robin across all 12 cities so target_count has rich geographic diversity
    ordered_candidates: list[dict[str, Any]] = []
    city_iters = {c: list(candidates_by_city[c]) for c in ordered_cities}
    while any(city_iters.values()):
        for c in ordered_cities:
            if city_iters[c]:
                ordered_candidates.append(city_iters[c].pop(0))

    print(
        f"[Collector] Discovered {stats['discovered_api_records']} API records; "
        f"{len(ordered_candidates)} pre-screened diverse candidates queued for download (need {needed}).",
        flush=True,
    )

    # Download & screen in batches until target_count usable images are collected
    lock = threading.Lock()
    kept_rows: dict[str, dict[str, Any]] = dict(existing_seg4_rows)
    screen_cache: dict[str, dict[str, Any]] = {}
    screen_cache_p = output_dir / "screening_metrics.json"
    if screen_cache_p.is_file():
        try:
            screen_cache = json.loads(screen_cache_p.read_text(encoding="utf-8"))
        except Exception:
            screen_cache = {}

    def _download_and_screen_one(cand: dict[str, Any]) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
        info = cand["raw"]
        p = cand["parsed"]
        iid = p["image_id"]
        dest = images_dir / f"{iid}.jpg"
        part = dest.with_suffix(".jpg.part")
        try:
            if not dest.is_file() or dest.stat().st_size == 0:
                url = info.get("thumb_original_url") or info.get("thumb_2048_url")
                if not url:
                    meta_resp = _thread_session().get(f"{API_BASE}{iid}", params={"fields": MAPILLARY_URL_FIELDS}, timeout=15)
                    if meta_resp.ok:
                        ud = meta_resp.json()
                        url = ud.get("thumb_original_url") or ud.get("thumb_2048_url")
                if not url:
                    return None
                with requests.get(url, timeout=45, stream=True) as r:
                    r.raise_for_status()
                    ctype = r.headers.get("Content-Type", "").lower()
                    if "image/" not in ctype:
                        raise RuntimeError(f"Non-image Content-Type: {ctype}")
                    with part.open("wb") as fh:
                        for chunk in r.iter_content(chunk_size=65536):
                            if chunk:
                                fh.write(chunk)
                    part.replace(dest)
            with Image.open(dest) as im:
                actual_w, actual_h = im.size
        except Exception:
            part.unlink(missing_ok=True)
            dest.unlink(missing_ok=True)
            with lock:
                stats["download_errors"] += 1
            return None
        finally:
            part.unlink(missing_ok=True)

        scr = screen_road_image(dest)
        sha = sha256_file(dest)
        dh = int(scr.get("dhash_int") or 0)

        with lock:
            if len(kept_rows) >= target_count:
                dest.unlink(missing_ok=True)
                stats["skipped_after_target_reached"] += 1
                return None

            if sha in existing_sha256:
                dest.unlink(missing_ok=True)
                stats["skipped_exact_sha256_dup"] += 1
                return None

            near_dup = any((dh ^ edh).bit_count() <= 3 for edh in existing_dhashes.values()) if dh else False
            if near_dup:
                dest.unlink(missing_ok=True)
                stats["skipped_near_dup_dhash"] += 1
                return None

            if not scr["usable"]:
                dest.unlink(missing_ok=True)
                stats[f"screened_out:{scr['reject_reason']}"] += 1
                return None

            existing_sha256.add(sha)
            if dh:
                existing_dhashes[iid] = dh

            creator_obj = info.get("creator") or {}
            username = creator_obj.get("username", "") if isinstance(creator_obj, dict) else str(creator_obj)
            creator_id = creator_obj.get("id", "") if isinstance(creator_obj, dict) else ""
            hint = p["hint"]
            cap_dt: dt.datetime = p["captured_dt"]

            row = {
                "image_id": iid,
                "filename": f"images/{iid}.jpg",
                "longitude": f"{p['longitude']:.6f}",
                "latitude": f"{p['latitude']:.6f}",
                "captured_at": str(info.get("captured_at", "")),
                "captured_iso": cap_dt.isoformat(),
                "sequence_id": p["sequence_id"],
                "creator": username,
                "creator_id": str(creator_id),
                "compass_angle": str(info.get("compass_angle", "")),
                "distance_from_seed_m": str(p["hint_distance_m"]),
                "source_url": f"https://www.mapillary.com/app/?pKey={iid}",
                "license": "CC BY-SA 4.0",
                "attribution": f"Mapillary contributor {username or 'unknown'} (pKey={iid}, CC BY-SA 4.0)",
                "city": hint["city"],
                "state": hint["state"],
                "width": str(actual_w),
                "height": str(actual_h),
                "is_pano": str(bool(info.get("is_pano", False))).lower(),
                "camera_type": str(info.get("camera_type", "")),
                "make": str(info.get("make", "")),
                "model": str(info.get("model", "")),
                "discovery_method": hint["discovery_method"],
                "hint_id": hint["hint_id"],
                "hint_date": hint["hint_date"],
                "days_from_hint": "" if p["days_from_hint"] is None else str(p["days_from_hint"]),
                "hint_distance_m": str(p["hint_distance_m"]),
                "geographic_overlap_flag": str(bool(p["near_existing_segment"])).lower(),
            }
            kept_rows[iid] = row
            scr["sha256"] = sha
            scr["actual_width"] = actual_w
            scr["actual_height"] = actual_h
            screen_cache[iid] = scr
            stats["newly_downloaded_usable"] += 1
            return row, scr

    batch_size = max(max_workers * 4, 24)
    idx_pos = 0
    while len(kept_rows) < target_count and idx_pos < len(ordered_candidates):
        remaining = target_count - len(kept_rows)
        # Fetch slight oversample to cover any quality-rejected frames
        chunk = ordered_candidates[idx_pos : idx_pos + max(batch_size, int(remaining * 1.25))]
        idx_pos += len(chunk)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_download_and_screen_one, c) for c in chunk]
            for f in as_completed(futs):
                f.result()
        print(
            f"[Collector] Progress: {len(kept_rows)}/{target_count} usable images "
            f"(processed {idx_pos}/{len(ordered_candidates)} candidates)",
            flush=True,
        )

    session.close()

    # Atomic save of manifest.csv, screening_metrics.json, and discovery_summary.json
    tmp_csv = manifest_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        for iid in sorted(kept_rows):
            w.writerow(kept_rows[iid])
    tmp_csv.replace(manifest_path)

    tmp_scr = screen_cache_p.with_suffix(".json.tmp")
    tmp_scr.write_text(json.dumps(screen_cache, indent=2), encoding="utf-8")
    tmp_scr.replace(screen_cache_p)

    city_dist = Counter(f"{r['city']}, {r['state']}" for r in kept_rows.values())
    seq_dist = Counter(r["sequence_id"] for r in kept_rows.values() if r["sequence_id"])
    summary = {
        "segment": "segment_004",
        "target_count": target_count,
        "total_images_in_segment": len(kept_rows),
        "unique_sequences": len(seq_dist),
        "city_distribution": dict(sorted(city_dist.items())),
        "stats": dict(stats),
        "municipal_hints_count_by_city": {k: len(v) for k, v in sorted(hints_by_city.items())},
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    sum_p = output_dir / "discovery_summary.json"
    tmp_sum = sum_p.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_sum.replace(sum_p)
    return summary
