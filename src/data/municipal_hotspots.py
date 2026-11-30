"""Expanded municipal 311 pothole & pavement deterioration geographic targeting for US cities.

All municipal records are treated strictly as geographic & temporal search hints,
never as image ground truth. Strict continental US + city-centroid bounds reject
invalid (0, 0) / Null Island coordinates.
"""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

EXPANSION_CITIES: list[dict[str, Any]] = [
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
    {
        "city": "Milwaukee",
        "state": "WI",
        "corridors": [
            ("W Wisconsin Ave & N 27th St", -87.9476, 43.0389),
            ("W North Ave & N Fond du Lac Ave", -87.9403, 43.0604),
            ("S 16th St & W National Ave", -87.9329, 43.0229),
            ("E Capitol Dr & N Holton St", -87.9050, 43.0897),
            ("W Oklahoma Ave & S 27th St", -87.9475, 42.9885),
            ("N MLK Jr Dr & W Locust St", -87.9154, 43.0715),
            ("W Vliet St & N 35th St", -87.9548, 43.0505),
            ("W Center St & N Teutonia Ave", -87.9307, 43.0760),
            ("S Kinnickinnic Ave & E Lincoln Ave", -87.8964, 43.0126),
            ("W Greenfield Ave & S Layton Blvd", -87.9345, 43.0157),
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
            ("W Chicago Ave & N Cicero Ave", -87.7458, 41.8949),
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
        ],
    },
    {
        "city": "Philadelphia",
        "state": "PA",
        "corridors": [
            ("N Broad St & W Lehigh Ave", -75.1545, 39.9942),
            ("W Girard Ave & N 40th St", -75.2022, 39.9742),
            ("Frankford Ave & E Allegheny Ave", -75.1099, 39.9963),
            ("S Broad St & W Oregon Ave", -75.1710, 39.9173),
            ("Market St & N 52nd St", -75.2250, 39.9619),
            ("N 5th St & W Olney Ave", -75.1318, 40.0369),
            ("Ridge Ave & W Huntingdon St", -75.1820, 39.9950),
            ("Kensington Ave & E Tioga St", -75.1072, 40.0033),
        ],
    },
    {
        "city": "Baltimore",
        "state": "MD",
        "corridors": [
            ("W North Ave & N Pennsylvania Ave", -76.6435, 39.3095),
            ("E Monument St & N Patterson Park Ave", -76.5844, 39.2981),
            ("Reisterstown Rd & W Belvedere Ave", -76.6852, 39.3490),
            ("S Hanover St & W Patapsco Ave", -76.6122, 39.2454),
            ("Harford Rd & E Cold Spring Ln", -76.5784, 39.3446),
            ("Edmondson Ave & N Hilton St", -76.6710, 39.2943),
            ("E Fayette St & N Broadway", -76.5936, 39.2913),
            ("S Monroe St & Washington Blvd", -76.6424, 39.2800),
        ],
    },
    {
        "city": "Cincinnati",
        "state": "OH",
        "corridors": [
            ("Reading Rd & E McMillan St", -84.4995, 39.1268),
            ("Glenway Ave & Warsaw Ave", -84.5681, 39.1088),
            ("Vine St & E Clifton Ave", -84.5137, 39.1180),
            ("Colerain Ave & Hopple St", -84.5446, 39.1342),
            ("Madison Rd & Edwards Rd", -84.4422, 39.1489),
            ("Gilbert Ave & E Court St", -84.5046, 39.1078),
            ("Hamilton Ave & Blue Rock St", -84.5413, 39.1604),
            ("Eastern Ave & Delta Ave", -84.4267, 39.1173),
        ],
    },
    {
        "city": "Columbus",
        "state": "OH",
        "corridors": [
            ("N High St & E Hudson St", -83.0085, 40.0158),
            ("E Main St & S James Rd", -82.9154, 39.9565),
            ("W Broad St & S Hague Ave", -83.0766, 39.9547),
            ("Cleveland Ave & E Weber Rd", -82.9760, 40.0185),
            ("Parsons Ave & E Livingston Ave", -82.9810, 39.9522),
            ("Sullivant Ave & S Central Ave", -83.0355, 39.9475),
            ("E 5th Ave & N 4th St", -82.9935, 39.9852),
            ("Morse Rd & Karl Rd", -82.9675, 40.0604),
        ],
    },
    {
        "city": "Toledo",
        "state": "OH",
        "corridors": [
            ("Monroe St & Secor Rd", -83.6213, 41.6817),
            ("Dorr St & N Detroit Ave", -83.5752, 41.6531),
            ("Cherry St & E Bancroft St", -83.5390, 41.6631),
            ("Sylvania Ave & Jackman Rd", -83.5880, 41.6934),
            ("E Broadway St & Starr Ave", -83.5072, 41.6462),
            ("Laskey Rd & Lewis Ave", -83.5621, 41.7068),
        ],
    },
    {
        "city": "Akron",
        "state": "OH",
        "corridors": [
            ("E Market St & S Arlington St", -81.5008, 41.0772),
            ("W Exchange St & S Maple St", -81.5318, 41.0764),
            ("Copley Rd & S Hawkins Ave", -81.5648, 41.0770),
            ("S Main St & Waterloo Rd", -81.5240, 41.0321),
            ("N Main St & E Cuyahoga Falls Ave", -81.5122, 41.1066),
            ("Kenmore Blvd & 14th St SW", -81.5522, 41.0457),
        ],
    },
    {
        "city": "Flint",
        "state": "MI",
        "corridors": [
            ("Saginaw St & University Ave", -83.6922, 43.0188),
            ("M.L. King Ave & W Pasadena Ave", -83.7042, 43.0471),
            ("Dort Hwy & Davison Rd", -83.6538, 43.0258),
            ("Corunna Rd & Ballenger Hwy", -83.7327, 43.0091),
            ("Franklin Ave & Davison Rd", -83.6710, 43.0256),
            ("Fenton Rd & W Atherton Rd", -83.7026, 42.9875),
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
            ("Burton St SW & Clyde Park Ave SW", -85.6933, 42.9340),
            ("Hall St SE & Eastern Ave SE", -85.6412, 42.9471),
            ("Plainfield Ave NE & Leonard St NE", -85.6567, 42.9859),
        ],
    },
    {
        "city": "St. Louis",
        "state": "MO",
        "corridors": [
            ("S Grand Blvd & Gravois Ave", -90.2423, 38.5993),
            ("N Kingshighway Blvd & Delmar Blvd", -90.2643, 38.6502),
            ("Natural Bridge Ave & N Grand Blvd", -90.2194, 38.6656),
            ("Chippewa St & S Kingshighway Blvd", -90.2683, 38.5916),
            ("Page Blvd & N Taylor Ave", -90.2496, 38.6552),
            ("S Broadway & Cherokee St", -90.2192, 38.5912),
            ("Olive St & N Jefferson Ave", -90.2116, 38.6345),
            ("Manchester Ave & S Hampton Ave", -90.2869, 38.6184),
        ],
    },
    {
        "city": "Kansas City",
        "state": "MO",
        "corridors": [
            ("Troost Ave & E 39th St", -94.5718, 39.0558),
            ("Independence Ave & Benton Blvd", -94.5498, 39.1066),
            ("Prospect Ave & E 31st St", -94.5529, 39.0706),
            ("Main St & W 39th St", -94.5858, 39.0566),
            ("Truman Rd & Paseo Blvd", -94.5665, 39.0949),
            ("Linwood Blvd & Paseo Blvd", -94.5648, 39.0695),
            ("Wornall Rd & W 75th St", -94.5936, 38.9923),
        ],
    },
    {
        "city": "Rochester",
        "state": "NY",
        "corridors": [
            ("E Main St & N Goodman St", -77.5861, 43.1613),
            ("Lake Ave & Driving Park Ave", -77.6305, 43.1782),
            ("Monroe Ave & S Goodman St", -77.5937, 43.1460),
            ("West Ave & Genesee St", -77.6368, 43.1518),
            ("Lyell Ave & Dewey Ave", -77.6366, 43.1628),
            ("N Clinton Ave & Norton St", -77.6064, 43.1846),
        ],
    },
    {
        "city": "Syracuse",
        "state": "NY",
        "corridors": [
            ("S Salina St & E Brighton Ave", -76.1469, 43.0181),
            ("Erie Blvd E & Teall Ave", -76.1194, 43.0522),
            ("W Genesee St & N Geddes St", -76.1712, 43.0507),
            ("James St & Teall Ave", -76.1192, 43.0631),
            ("N Salina St & Butternut St", -76.1536, 43.0628),
            ("South Ave & W Onondaga St", -76.1612, 43.0405),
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
        ],
    },
    {
        "city": "Madison",
        "state": "WI",
        "corridors": [
            ("E Washington Ave & N First St", -89.3635, 43.0906),
            ("University Ave & N Midvale Blvd", -89.4518, 43.0672),
            ("S Park St & W Badger Rd", -89.3941, 43.0418),
            ("Williamson St & S Few St", -89.3660, 43.0790),
            ("N Sherman Ave & Aberg Ave", -89.3649, 43.1127),
        ],
    },
    {
        "city": "Green Bay",
        "state": "WI",
        "corridors": [
            ("W Mason St & S Military Ave", -88.0628, 44.5136),
            ("Velp Ave & Atkinson Dr", -88.0342, 44.5446),
            ("Main St & S Monroe Ave", -88.0190, 44.5176),
            ("Shawano Ave & N Fisk St", -88.0468, 44.5228),
        ],
    },
    {
        "city": "Appleton",
        "state": "WI",
        "corridors": [
            ("W College Ave & N Richmond St", -88.4154, 44.2619),
            ("E Wisconsin Ave & N Meade St", -88.3965, 44.2725),
            ("S Oneida St & E Calumet St", -88.4050, 44.2442),
        ],
    },
]


def _make_session() -> requests.Session:
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504])))
    return s


def _parse_dt_str(val: Any) -> str:
    if val in (None, ""):
        return ""
    if isinstance(val, (int, float)):
        ts = float(val) / (1000.0 if float(val) > 1e12 else 1.0)
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    s = str(val).strip()
    if s.isdigit() and len(s) >= 10:
        ts = float(s) / (1000.0 if len(s) >= 13 else 1.0)
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    return s[:10]


def fetch_expanded_municipal_hotspots(
    cache_path: Path,
    *,
    refresh: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch geocoded 311 pothole complaints & low-PCI street hotspots across 23 US cities."""
    if cache_path.is_file() and not refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if len(data) >= 18:
                return data
        except Exception:
            pass

    city_centers = {
        f"{c['city']}, {c['state']}": (
            sum(lon for _, lon, _ in c["corridors"]) / len(c["corridors"]),
            sum(lat for _, _, lat in c["corridors"]) / len(c["corridors"]),
        )
        for c in EXPANSION_CITIES
    }

    hints: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add(city: str, state: str, hid: str, lon: Any, lat: Any, date_val: Any, label: str, source: str) -> None:
        try:
            flon, flat = float(lon), float(lat)
        except (TypeError, ValueError):
            return
        if not (24.0 <= flat <= 50.0 and -125.0 <= flon <= -66.0):
            return
        ckey = f"{city}, {state}"
        center = city_centers.get(ckey)
        if center is not None and (abs(flat - center[1]) > 0.65 or abs(flon - center[0]) > 0.90):
            return
        hints[ckey].append({
            "hint_id": str(hid),
            "city": city,
            "state": state,
            "longitude": round(flon, 6),
            "latitude": round(flat, 6),
            "hint_date": _parse_dt_str(date_val),
            "label": str(label)[:120],
            "discovery_method": source,
        })

    sess = _make_session()

    # 1. Detroit Improve 311 Potholes
    try:
        r = sess.get(
            "https://services2.arcgis.com/qvkbeam7Wirps6zC/arcgis/rest/services/improve_detroit/FeatureServer/0/query",
            params={
                "where": "request_type LIKE '%Pothole%' AND latitude IS NOT NULL AND created_at >= DATE '2022-01-01'",
                "outFields": "issue_id,request_type,created_at,latitude,longitude,address",
                "outSR": "4326",
                "resultRecordCount": 250,
                "f": "json",
            },
            timeout=25,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                _add("Detroit", "MI", a.get("issue_id", ""), a.get("longitude") or g.get("x"), a.get("latitude") or g.get("y"), a.get("created_at"), a.get("address", "Detroit 311"), "detroit_improve_311")
    except Exception as exc:
        print(f"[Hotspots] Detroit 311 warning: {exc}")

    # 2. Pittsburgh WPRDC 311 Potholes
    try:
        r = sess.get(
            "https://data.wprdc.org/api/3/action/datastore_search_sql",
            params={
                "sql": (
                    'SELECT "_id", "group_id", "create_date_utc", "request_type_name", "street", "latitude", "longitude" '
                    'FROM "29462525-62a6-45bf-9b5e-ad2e1c06348d" '
                    'WHERE "request_type_name" ILIKE \'%Pothole%\' AND "latitude" IS NOT NULL '
                    'ORDER BY "create_date_utc" DESC LIMIT 250'
                )
            },
            timeout=20,
        )
        if r.ok and r.json().get("success"):
            for row in r.json().get("result", {}).get("records", []):
                _add("Pittsburgh", "PA", row.get("group_id") or row.get("_id", ""), row.get("longitude"), row.get("latitude"), row.get("create_date_utc"), row.get("street", "Pittsburgh 311"), "pittsburgh_311_pothole")
    except Exception as exc:
        print(f"[Hotspots] Pittsburgh 311 warning: {exc}")

    # 3. Philadelphia Carto 311 Street Defects
    try:
        r = sess.get(
            "https://phl.carto.com/api/v2/sql",
            params={
                "q": "SELECT service_request_id, requested_datetime, address, lat, lon FROM public_cases_fc WHERE service_name = 'Street Defect' AND lat IS NOT NULL AND requested_datetime >= '2022-01-01' ORDER BY requested_datetime DESC LIMIT 250"
            },
            timeout=20,
        )
        if r.ok:
            for row in r.json().get("rows", []):
                _add("Philadelphia", "PA", row.get("service_request_id", ""), row.get("lon"), row.get("lat"), row.get("requested_datetime"), row.get("address", "Philly Street Defect"), "philadelphia_311_defect")
    except Exception as exc:
        print(f"[Hotspots] Philadelphia 311 warning: {exc}")

    # 4. Chicago 311 Potholes
    try:
        r = sess.get(
            "https://data.cityofchicago.org/resource/v6vf-nfxy.json",
            params={
                "$where": "sr_type LIKE '%Pothole%' AND latitude IS NOT NULL AND created_date >= '2022-01-01T00:00:00'",
                "$select": "sr_number,created_date,street_address,latitude,longitude",
                "$order": "created_date DESC",
                "$limit": 250,
            },
            timeout=15,
        )
        if r.ok:
            for row in r.json():
                _add("Chicago", "IL", row.get("sr_number", ""), row.get("longitude"), row.get("latitude"), row.get("created_date"), row.get("street_address", "Chicago 311"), "chicago_311_pothole")
    except Exception as exc:
        print(f"[Hotspots] Chicago 311 warning: {exc}")

    # 5. Cleveland 311 Potholes
    try:
        r = sess.get(
            "https://services3.arcgis.com/dty2kHktVXHrqO8i/arcgis/rest/services/Data_311/FeatureServer/0/query",
            params={
                "where": "service_name LIKE '%Pothole%'",
                "outFields": "service_request_id,requested_datetime,lat,long,address",
                "outSR": "4326",
                "resultRecordCount": 250,
                "f": "json",
            },
            timeout=15,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                g = feat.get("geometry") or {}
                _add("Cleveland", "OH", a.get("service_request_id", ""), a.get("long") or g.get("x"), a.get("lat") or g.get("y"), a.get("requested_datetime"), a.get("address", "Cleveland 311"), "cleveland_311")
    except Exception as exc:
        print(f"[Hotspots] Cleveland 311 warning: {exc}")

    # 6. Cincinnati 311 Potholes
    try:
        r = sess.get(
            "https://data.cincinnati-oh.gov/resource/gcej-gmiw.json",
            params={
                "$where": "upper(sr_type_desc) LIKE '%POTHOLE%' AND latitude IS NOT NULL",
                "$select": "sr_number,date_created,address,latitude,longitude",
                "$order": "date_created DESC",
                "$limit": 250,
            },
            timeout=15,
        )
        if r.ok:
            for row in r.json():
                _add("Cincinnati", "OH", row.get("sr_number", ""), row.get("longitude"), row.get("latitude"), row.get("date_created"), row.get("address", "Cincinnati 311"), "cincinnati_311_pothole")
    except Exception as exc:
        print(f"[Hotspots] Cincinnati 311 warning: {exc}")

    # 7. Kansas City 311 Potholes
    try:
        r = sess.get(
            "https://data.kcmo.org/resource/7at3-sxhp.json",
            params={
                "$where": "upper(type) LIKE '%POTHOLE%' AND ycoordinate IS NOT NULL",
                "$select": "case_id,creation_date,street_address,xcoordinate,ycoordinate",
                "$order": "creation_date DESC",
                "$limit": 250,
            },
            timeout=15,
        )
        if r.ok:
            for row in r.json():
                _add("Kansas City", "MO", row.get("case_id", ""), row.get("xcoordinate"), row.get("ycoordinate"), row.get("creation_date"), row.get("street_address", "KC 311"), "kcmo_311_pothole")
    except Exception as exc:
        print(f"[Hotspots] Kansas City 311 warning: {exc}")

    # 8. Minneapolis 311 Potholes + Low-PCI Pavement Segments
    for yr in ("2025", "2024"):
        try:
            r = sess.get(
                f"https://services.arcgis.com/afSMGVsC7QlRK1kZ/arcgis/rest/services/Public_311_{yr}/FeatureServer/0/query",
                params={"where": "TYPENAME LIKE '%Pothole%' OR TITLE LIKE '%Pothole%'", "outFields": "CASEID,TYPENAME,OPENEDDATETIME", "outSR": "4326", "resultRecordCount": 120, "f": "json"},
                timeout=15,
            )
            if r.ok:
                for feat in r.json().get("features", []):
                    a = feat.get("attributes") or {}
                    g = feat.get("geometry") or {}
                    _add("Minneapolis", "MN", a.get("CASEID", ""), g.get("x"), g.get("y"), a.get("OPENEDDATETIME"), a.get("TYPENAME", "Minneapolis 311"), f"minneapolis_311_{yr}")
        except Exception:
            pass
    try:
        r = sess.get(
            "https://services.arcgis.com/afSMGVsC7QlRK1kZ/arcgis/rest/services/PWStreetPavementMgmt/FeatureServer/0/query",
            params={"where": "PCI_BRANCH_AVG IS NOT NULL AND PCI_BRANCH_AVG < 50", "outFields": "GBSID,STREET_NAME,PCI_BRANCH_AVG", "outSR": "4326", "resultRecordCount": 120, "f": "json"},
            timeout=15,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                a = feat.get("attributes") or {}
                paths = (feat.get("geometry") or {}).get("paths") or []
                if paths and paths[0]:
                    mid = paths[0][len(paths[0]) // 2]
                    _add("Minneapolis", "MN", a.get("GBSID", ""), mid[0], mid[1], "", f"{a.get('STREET_NAME', 'Road')} PCI={a.get('PCI_BRANCH_AVG')}", "minneapolis_low_pci_pavement")
    except Exception:
        pass

    # 9. Always include curated urban & residential deteriorated road corridors
    for entry in EXPANSION_CITIES:
        city, state = entry["city"], entry["state"]
        for idx, (label, lon, lat) in enumerate(entry["corridors"]):
            _add(city, state, f"corridor_{city.lower().replace(' ', '_')}_{idx}", lon, lat, "", label, "curated_urban_residential_corridor")

    sess.close()
    out = dict(hints)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
