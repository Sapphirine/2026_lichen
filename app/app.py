"""Namib Lichen Explorer: paper -> study site -> lichen, suitability and was-here maps.

Hugging Face Space version of notebook 05.
Files expected next to this script:
  model_lichen.joblib, model_suit.joblib  (saved by notebook 02)
  namibia.geojson                         (Natural Earth 1:50m outline, included)
Secret (Space settings -> Variables and secrets): OPENAI_API_KEY  (only needed for the paper step)
"""
import os, io, re, json, math, time, pickle, hashlib, itertools, threading, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np, pandas as pd, requests, joblib
import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import shape, Point
from pyproj import Transformer

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------- models and geography
LM = joblib.load(os.path.join(HERE, 'model_lichen.joblib'))
SM = joblib.load(os.path.join(HERE, 'model_suit.joblib'))
LICHEN_MODEL, LICHEN_FEATS = LM['model'], LM['feats']
SUIT_MODEL, SUIT_TERR = SM['model'], SM['terr']

with open(os.path.join(HERE, 'namibia.geojson')) as f:
    # ~5 km buffer: the 1:50m outline is coarse, and coastal sites must not be refused by mistake
    NAMIBIA = shape(json.load(f)['geometry']).buffer(0.05)
CENTRAL_NAMIB = (-24.5, -21.0, 13.8, 15.8)          # lat min, lat max, lon min, lon max: where the labels are

def in_namibia(lat, lon):
    return lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon) \
        and NAMIBIA.contains(Point(float(lon), float(lat)))

def in_central_namib(lat, lon):
    a0, a1, o0, o1 = CENTRAL_NAMIB
    return a0 < lat < a1 and o0 < lon < o1

# ----------------------------------------------------------------------------- LLM client (optional)
LLM, LLM_MODEL = None, os.environ.get('LLM_MODEL', 'gpt-4o-mini')
if os.environ.get('OPENAI_API_KEY'):
    from openai import OpenAI
    LLM = OpenAI(api_key=os.environ['OPENAI_API_KEY'], timeout=120, max_retries=2)

# ----------------------------------------------------------------------------- paper -> sites
from pypdf import PdfReader
from bs4 import BeautifulSoup

TOOL = {'type': 'function', 'function': {'name': 'record_sites',
  'description': 'Record every distinct field or sampling site in the text that the study visited or sampled.',
  'parameters': {'type': 'object', 'properties': {'sites': {'type': 'array', 'items': {'type': 'object', 'properties': {
      'site_name': {'type': 'string'},
      'latitude_text': {'type': ['string', 'null'], 'description': 'latitude exactly as written'},
      'longitude_text': {'type': ['string', 'null'], 'description': 'longitude exactly as written'},
      'latitude_dd': {'type': ['number', 'null'], 'description': 'decimal degrees, negative for south'},
      'longitude_dd': {'type': ['number', 'null'], 'description': 'decimal degrees, negative for west'},
      'evidence_quote': {'type': 'string', 'description': 'sentence copied VERBATIM from the text'}},
    'required': ['site_name', 'evidence_quote']}}}, 'required': ['sites']}}}
SYSTEM = ('You extract structured data about field and sampling sites from scientific text. Use only what '
          'the text states; never guess. Copy coordinate text and evidence_quote word for word. '
          'Answer by calling record_sites.')
norm = lambda s: re.sub(r'\W+', ' ', str(s)).lower().strip()

# coordinate parser v2 (same as notebook 04b): handles curly quotes, doubled primes, comma-as-degree,
# garbled PDF symbols, and hemispheres given only in a table header (sign taken from the LLM's decimals)
DEG = r"[°º˚]|\bdeg\b|(?<=\d)u(?=\d)"
MIN = r"['′’´]|(?<=\d)9(?=\s*\d*[\"″NSEW\s,])"
SEC = r"[\"″”“]|''|′′|’’"
def _f(x): return float(x.replace(',', '.')) if x else 0.0
DMS = re.compile(rf"(?P<h1>[NSEW])?\s*(?P<d>\d{{1,3}}(?:\.\d+)?)\s*(?:{DEG}|,(?=\s*\d{{1,2}}\s*[′']))\s*(?:(?P<m>\d{{1,2}}(?:\.\d+)?)\s*(?:{MIN})\s*)?(?:(?P<s>\d{{1,2}}(?:\.\d+)?)\s*(?:{SEC})\s*)?(?P<h2>[NSEW])?")
DEC = re.compile(r"(?P<h1>[NSEW])?\s*(?P<v>-?\d{1,3}\.\d{2,})\s*°?\s*(?P<h2>[NSEW])\b")
SEMI = re.compile(r"(?<![\d;])(\d{1,3})\s*;\s*(\d{1,2})\s*;\s*(\d{1,2}(?:\.\d+)?)(?![\d;])")

def parse_coords(t, sign_hint=(np.nan, np.nan)):
    t = t or ''
    lat = lon = np.nan
    def put(v, h):
        nonlocal lat, lon
        if h in 'NS' and np.isnan(lat): lat = -v if h == 'S' else v
        if h in 'EW' and np.isnan(lon): lon = -v if h == 'W' else v
    for m in DMS.finditer(t):
        h = m['h1'] or m['h2']
        if not h or not (m['m'] or m['s'] or re.search(DEG, m.group(0))): continue
        put(float(m['d']) + _f(m['m']) / 60 + _f(m['s']) / 3600, h)
    for m in DEC.finditer(t):
        put(abs(float(m['v'])), m['h1'] or m['h2'])
    if np.isnan(lat) and np.isnan(lon):
        bare = [float(m['d']) + _f(m['m']) / 60 + _f(m['s']) / 3600 for m in DMS.finditer(t)
                if not (m['h1'] or m['h2']) and re.search(DEG, m.group(0)) and (m['m'] or m['s'])]
        if len(bare) >= 2:
            sg = lambda h: -1 if (h is not None and np.isfinite(h) and h < 0) else 1
            lat, lon = sg(sign_hint[0]) * bare[0], sg(sign_hint[1]) * bare[1]
    if np.isnan(lat) or np.isnan(lon):
        trip = [float(a) + float(b) / 60 + float(c) / 3600 for a, b, c in SEMI.findall(t)]
        if len(trip) >= 2:
            s_lat = -1 if re.search(r"lat\.?\s*S|°\s*S|\bS\b", t) else (-1 if np.isfinite(sign_hint[0]) and sign_hint[0] < 0 else 1)
            s_lon = -1 if re.search(r"long?\.?\s*W|°\s*W|\bW\b", t) else (-1 if np.isfinite(sign_hint[1]) and sign_hint[1] < 0 else 1)
            if np.isnan(lat): lat = s_lat * trip[0]
            if np.isnan(lon): lon = s_lon * trip[1]
    return lat, lon

def get_text(url, pdf_file):
    if pdf_file is not None:
        path = pdf_file if isinstance(pdf_file, str) else pdf_file.name
        return '\n'.join(p.extract_text() or '' for p in PdfReader(path).pages)
    if not url or not url.strip():
        raise gr.Error('Paste a paper URL or upload a PDF first.')
    r = requests.get(url.strip(), timeout=60, headers={'User-Agent': 'Mozilla/5.0'})
    r.raise_for_status()
    if 'pdf' in r.headers.get('content-type', '') or url.lower().endswith('.pdf'):
        return '\n'.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(r.content)).pages)
    return BeautifulSoup(r.text, 'html.parser').get_text(' ')

def coord_chunks(text, size=5000, max_chunks=12):
    # only send chunks that look like they contain coordinates (cheaper and faster)
    hits = [m.start() for m in re.finditer(r'\d{1,3}\s*[°º˚]\s*\d|[-]?\d{1,3}\.\d{3,}', text)]
    spans = sorted({max(0, h - size // 2) // size for h in hits})
    return [text[s * size:(s + 1) * size + 500] for s in spans][:max_chunks]

def num(x):
    try: return float(x)
    except (TypeError, ValueError): return np.nan

def extract_sites(url, pdf_file, progress=gr.Progress()):
    if LLM is None:
        raise gr.Error('The paper step needs an OpenAI key (Space secret OPENAI_API_KEY). '
                       'You can still type coordinates in tab 2.')
    text = get_text(url, pdf_file)
    chunks = coord_chunks(text)
    if not chunks:
        return pd.DataFrame({'note': ['No coordinate-like text found in this document.']}), gr.update(choices=[], value=None), pd.DataFrame()
    rows = []
    for i, ch in enumerate(chunks):
        progress((i + 1) / len(chunks), desc=f'reading chunk {i + 1}/{len(chunks)}')
        resp = LLM.chat.completions.create(model=LLM_MODEL, temperature=0, max_tokens=1500, tools=[TOOL],
            tool_choice={'type': 'function', 'function': {'name': 'record_sites'}},
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': ch}])
        tc = resp.choices[0].message.tool_calls
        try: sites = json.loads(tc[0].function.arguments).get('sites', []) if tc else []
        except Exception: sites = []
        for s in sites:
            hint = (num(s.get('latitude_dd')), num(s.get('longitude_dd')))
            # coordinates are converted in code from the quoted text; the LLM's own decimals are only a fallback
            lat, lon = parse_coords(f"{s.get('latitude_text') or ''} {s.get('longitude_text') or ''}", hint)
            if np.isnan(lat) or np.isnan(lon):
                lat, lon = parse_coords(s.get('evidence_quote', ''), hint)
            how = 'code'
            if np.isnan(lat) or np.isnan(lon):
                lat, lon, how = hint[0], hint[1], 'LLM'
            if np.isnan(lat) or np.isnan(lon): continue
            rows.append({'site_name': s.get('site_name', ''), 'latitude': round(lat, 5), 'longitude': round(lon, 5),
                         'in_Namibia': in_namibia(lat, lon), 'converted_by': how,
                         'quote_verified': norm(s.get('evidence_quote', ''))[:80] in norm(ch),
                         'evidence_quote': s.get('evidence_quote', '')})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame({'note': ['No sites with coordinates found.']}), gr.update(choices=[], value=None), pd.DataFrame()
    # merge near-duplicates (same site reported twice, within ~100 m)
    df['_k'] = list(zip((df.latitude * 1000).round(), (df.longitude * 1000).round()))
    df = df.drop_duplicates('_k').drop(columns='_k').sort_values('in_Namibia', ascending=False).reset_index(drop=True)
    ok = df[df.in_Namibia]
    choices = [f'{i}: {r.site_name} ({r.latitude:.4f}, {r.longitude:.4f})' for i, r in ok.iterrows()]
    if not choices:
        gr.Warning('Sites were found, but none are inside Namibia, so they cannot be mapped.')
    return df, gr.update(choices=choices, value=choices[0] if choices else None), df

# ----------------------------------------------------------------------------- area -> features -> maps
import pystac_client, planetary_computer as pc, odc.stac
_CATALOG = None
def catalog():
    # opened on first use, so a slow catalogue never stops the app from starting
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=pc.sign_inplace)
    return _CATALOG
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIPLEX='YES', GDAL_HTTP_VERSION='2',
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.TIF',
                  VSI_CACHE='TRUE', GDAL_CACHEMAX='512',
                  GDAL_INGESTED_BYTES_AT_OPEN='32768',   # read each file's header in one request instead of several
                  GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='1')

# B08 (10 m NIR) is not used by any index (they use B8A), so it is not downloaded
BANDS = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12']
BI = {b: i for i, b in enumerate(BANDS)}
PB = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12']
ALREADY = [{'B04', 'B8A'}, {'B05', 'B8A'}, {'B05', 'B07'}, {'B03', 'B8A'}, {'B8A', 'B11'}, {'B8A', 'B12'}, {'B02', 'B04'}]
PAIRS = [(x, y) for x, y in itertools.combinations(PB, 2) if {x, y} not in ALREADY]
KEEP_SCL = [4, 5, 6, 7, 11]
THREADS = 24          # scenes downloaded at once
BAND_THREADS = 10     # files per scene downloaded at once (9 bands + cloud mask)
nd = lambda x, y: (x - y) / (x + y + 1e-6)

def indices(cube):
    b = {k: cube[:, i] for k, i in BI.items()}
    blue, green, red, re1, re2, re3 = b['B02'], b['B03'], b['B04'], b['B05'], b['B06'], b['B07']
    nir, sw1, sw2 = b['B8A'], b['B11'], b['B12']
    out = {'NDVI': nd(nir, red), 'NDRE1': nd(nir, re1), 'RE_slope': nd(re3, re1),
        'S2REP': 705 + 35 * ((red + re3) / 2 - re1) / (re2 - re1 + 1e-6), 'GNDVI': nd(nir, green),
        'EVI': 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1), 'SAVI': 1.5 * (nir - red) / (nir + red + 0.5),
        'MSAVI': (2 * nir + 1 - np.sqrt(np.maximum((2 * nir + 1) ** 2 - 8 * (nir - red), 0))) / 2,
        'NDWI': nd(green, nir), 'NDMI': nd(nir, sw1), 'NBR': nd(nir, sw2), 'NDBI': nd(sw1, nir),
        'BSI': nd(sw1 + red, nir + blue), 'CI_crust': 1 - nd(red, blue),
        'BSCI': (1 - 2 * np.abs(red - green)) / ((green + red + nir) / 3 + 1e-6),
        'CRI1': 1 / (blue + 1e-3) - 1 / (green + 1e-3), 'red_green': red / (green + 1e-6),
        'red_blue': red / (blue + 1e-6), 'SWIR_ratio': sw1 / (sw2 + 1e-6),
        'brightness': (blue + green + red + nir + sw1 + sw2) / 6}
    for x, y in PAIRS: out[f'ND_{x}_{y}'] = nd(b[x], b[y])
    return out

def features_from_cube(cube, fog_k=3.0):
    blue = cube[:, 0]
    med = np.nanmedian(blue, 0); mad = np.nanmedian(np.abs(blue - med), 0) * 1.4826
    fog = blue > med + fog_k * np.maximum(mad, 0.005)
    cube = np.where(fog[:, None], np.nan, cube)
    n_clear = (~np.isnan(cube[:, 0])).sum(0)
    feats = {}
    for k, x in indices(cube).items():
        x = np.where(np.isfinite(x), x, np.nan)
        p10, p50, p90 = np.nanpercentile(x, [10, 50, 90], axis=0)
        feats[f'{k}_med'] = p50; feats[f'{k}_range'] = p90 - p10
    return feats, n_clear

def terrain(dem, res, n_clear, n_scenes):
    gy, gx = np.gradient(dem, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    return {'elevation': dem, 'slope': slope, 'westness': -np.sin(np.radians(aspect)),
            'northness': np.cos(np.radians(aspect)), 'fog_exposure': 1 - n_clear / max(n_scenes, 1)}

def predict_maps(feats, T, n_clear, min_obs=10):
    H, W = n_clear.shape
    X = np.column_stack([feats[f].ravel() for f in LICHEN_FEATS])
    ok = n_clear.ravel() >= min_obs
    p = np.full(H * W, np.nan, np.float32)
    if ok.any(): p[ok] = LICHEN_MODEL.predict_proba(X[ok])[:, 1]
    Xs = np.column_stack([np.nan_to_num(T[k]).ravel() for k in SUIT_TERR])
    s = SUIT_MODEL.predict_proba(Xs)[:, 1].astype(np.float32)
    p, s = p.reshape(H, W), s.reshape(H, W)
    was = ((s >= 0.7) & (p < 0.3)).astype(np.float32); was[np.isnan(p)] = np.nan
    return p, s, was

def pixel_latlon(gbox, epsg):
    """latitude/longitude of every pixel centre, for the hover read-out"""
    H, W = gbox.shape
    A = gbox.affine
    cols, rows = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = A.c + A.a * cols + A.b * rows
    y = A.f + A.d * cols + A.e * rows
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(x, y)
    return lat, lon

MAP_TABS = ['True colour', 'Lichen-field probability', 'Habitat suitability', 'Was-here over current lichen']

def make_figures(rgb, p, s, was, lat, lon, title, max_px=400):
    """one interactive map per tab; hovering any pixel shows its latitude, longitude and model values"""
    step = max(1, int(math.ceil(max(p.shape) / max_px)))          # thin very large areas for the browser
    sl = (slice(None, None, step), slice(None, None, step))
    rgb, p, s, was, lat, lon = rgb[sl], p[sl], s[sl], was[sl], lat[sl], lon[sl]
    H, W = p.shape
    cd = np.dstack([lat, lon, np.nan_to_num(p, nan=-1), s, (was == 1).astype(float)])
    hover = ('<b>%{customdata[0]:.5f}, %{customdata[1]:.5f}</b><br>'
             'lichen probability: %{customdata[2]:.2f}<br>suitability: %{customdata[3]:.2f}<extra></extra>')
    cbar = lambda t: dict(thickness=14, len=0.8, title=dict(text=t, side='right'))

    def base(name, traces):
        fig = go.Figure(traces)
        fig.add_trace(go.Scatter(x=[(W - 1) / 2], y=[(H - 1) / 2], mode='markers', hoverinfo='skip', showlegend=False,
                                 marker=dict(symbol='cross-thin', size=18, line=dict(width=2.5, color='cyan'))))
        fig.update_xaxes(visible=False, constrain='domain')
        fig.update_yaxes(visible=False, autorange='reversed', scaleanchor='x', constrain='domain')
        fig.update_layout(title=dict(text=f'{name}<br><sup>{title}</sup>', x=0.5), height=640,
                          margin=dict(l=10, r=10, t=70, b=10), hoverlabel=dict(bgcolor='white', font_size=13),
                          paper_bgcolor='white', plot_bgcolor='white', dragmode='zoom')
        return fig

    figs = {}
    # true colour, with an invisible layer that carries the hover read-out
    figs[MAP_TABS[0]] = base(MAP_TABS[0], [
        go.Image(z=(np.nan_to_num(rgb) * 255).astype(np.uint8), hoverinfo='skip'),
        go.Heatmap(z=np.zeros((H, W)), opacity=0, showscale=False, customdata=cd, hovertemplate=hover)])
    figs[MAP_TABS[1]] = base(MAP_TABS[1], [
        go.Heatmap(z=p, zmin=0, zmax=1, colorscale='YlOrBr', customdata=cd, hovertemplate=hover,
                   colorbar=cbar('probability of lichen field'))])
    figs[MAP_TABS[2]] = base(MAP_TABS[2], [
        go.Heatmap(z=s, zmin=0, zmax=1, colorscale='Viridis', customdata=cd, hovertemplate=hover,
                   colorbar=cbar('suitability (terrain + fog)'))])
    figs[MAP_TABS[3]] = base(MAP_TABS[3], [
        go.Heatmap(z=p, zmin=0, zmax=1, colorscale='Greys', customdata=cd, hovertemplate=hover,
                   colorbar=cbar('current lichen probability')),
        go.Heatmap(z=np.where(was == 1, 1.0, np.nan), zmin=0, zmax=1, showscale=False,
                   colorscale=[[0, '#e8211c'], [1, '#e8211c']], customdata=cd,
                   hovertemplate=hover.replace('<extra>', '<br><b>was-here candidate</b><extra>'))])
    return [figs[k] for k in MAP_TABS]

def check_location(lat, lon, km):
    if lat is None or lon is None:
        raise gr.Error('Enter a latitude and a longitude.')
    lat, lon, km = float(lat), float(lon), float(km)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise gr.Error('That is not a valid latitude/longitude.')
    if lat > 0 or lon < 0:
        raise gr.Error(f'({lat:.4f}, {lon:.4f}) is in the wrong hemisphere for Namibia. Namibian latitudes are '
                       'negative (south) and longitudes positive (east), e.g. -23.0564, 14.6345.')
    if not in_namibia(lat, lon):
        raise gr.Error(f'({lat:.4f}, {lon:.4f}) is outside Namibia. The models were trained on Namibian lichen '
                       'fields, so this app only maps locations inside Namibia.')
    warn = ''
    if not in_central_namib(lat, lon):
        warn = ('**Note:** this point is in Namibia but outside the Central Namib, where the training labels are. '
                'Treat the lichen and suitability maps as unreliable here.\n\n')
    return lat, lon, km, warn

def analyze(lat, lon, km, max_scenes, progress=None):
    lat, lon, km, warn = check_location(lat, lon, km)
    dlat = km / 2 / 111.0; dlon = km / 2 / (111.0 * math.cos(math.radians(lat)))
    bbox = [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
    items = list(catalog().search(collections=['sentinel-2-l2a'], bbox=bbox, datetime='2023-01-01/2026-12-31',
                                query={'eo:cloud_cover': {'lt': 60}}).items())
    if not items:
        raise gr.Error('No Sentinel-2 scenes found for this area.')
    meta = pd.DataFrame([{'i': i, 'month': str(it.datetime)[:7], 'cloud': it.properties['eo:cloud_cover'],
                          'tile': it.properties.get('s2:mgrs_tile')} for i, it in enumerate(items)])
    tile = meta.tile.mode()[0]
    pick = meta[meta.tile == tile].sort_values('cloud').groupby('month').head(1).sort_values('month').head(int(max_scenes))
    chosen = [items[i] for i in pick.i]
    epsg = int(str(chosen[0].properties.get('proj:epsg') or chosen[0].properties.get('proj:code', '32733')).split(':')[-1])
    t_dl = time.time()
    ds0 = odc.stac.load([chosen[0]], bands=BANDS + ['SCL'], bbox=bbox, crs=f'EPSG:{epsg}', resolution=20,
                        resampling={'*': 'average', 'SCL': 'nearest'}, pool=BAND_THREADS).isel(time=0)
    gbox = ds0.odc.geobox; H, W = ds0.sizes['y'], ds0.sizes['x']
    cube = np.full((len(chosen), len(BANDS), H, W), np.nan, np.float32)
    def load_one(k):
        it = chosen[k]
        ds = ds0 if k == 0 else odc.stac.load([it], bands=BANDS + ['SCL'], geobox=gbox,
                                              resampling={'*': 'average', 'SCL': 'nearest'}, pool=BAND_THREADS).isel(time=0)
        off = 1000 if float(it.properties.get('s2:processing_baseline', '0')) >= 4.0 else 0
        ok = np.isin(ds['SCL'].values, KEEP_SCL) & (ds['B04'].values > 0)
        for j, b in enumerate(BANDS):
            cube[k, j] = np.where(ok, (ds[b].values.astype(np.float32) - off) / 1e4, np.nan)
    def load_dem():
        dem_items = list(catalog().search(collections=['cop-dem-glo-30'], bbox=bbox).items())
        return odc.stac.load(dem_items, bands=['data'], geobox=gbox, resampling='bilinear').data.max('time').values.astype(np.float32)
    done = 0
    with ThreadPoolExecutor(THREADS) as ex:
        dem_job = ex.submit(load_dem)                      # elevation downloads alongside the scenes
        for fut in as_completed([ex.submit(load_one, k) for k in range(len(chosen))]):
            fut.result(); done += 1
            if progress is not None: progress(done / len(chosen), desc=f'downloading scene {done}/{len(chosen)}')
        dem = dem_job.result()
    t_dl = time.time() - t_dl
    if progress is not None: progress(1.0, desc='computing features and maps')
    t_cp = time.time()
    feats, n_clear = features_from_cube(cube)
    T = terrain(dem, 20, n_clear, n_clear.max())
    p, s, was = predict_maps(feats, T, n_clear)
    rgb = np.dstack([np.nanmedian(cube[:, BI[b]], 0) for b in ['B04', 'B03', 'B02']])
    rgb = np.clip(rgb / np.nanpercentile(rgb, 99), 0, 1)
    plat, plon = pixel_latlon(gbox, epsg)
    px_km2 = 0.02 ** 2
    t_cp = time.time() - t_cp
    figs = make_figures(rgb, p, s, was, plat, plon,
                      f'{lat:.4f}, {lon:.4f} · {km:g} km square · {len(chosen)} scenes 2023–26')
    text = (warn + f'**{len(chosen)} scenes** from tile {tile} (least cloudy per month, 2023–2026), {H} × {W} pixels at 20 m.\n\n'
            f'- Likely lichen field today (P ≥ 0.5): **{np.nansum(p >= 0.5) * px_km2:.2f} km²**\n'
            f'- Highly suitable by terrain and fog (≥ 0.7): **{np.sum(s >= 0.7) * px_km2:.2f} km²**\n'
            f'- Was-here candidates (suitable, little lichen today): **{np.nansum(was) * px_km2:.2f} km²**\n\n'
            '_Switch maps with the tabs below. Hover over any map to read latitude, longitude and model values. '
            'Was-here cells are places to check, not proof of loss._'
            f'\n\n_Downloading images: {t_dl:.0f} s · features and models: {t_cp:.0f} s._')
    return figs, text

CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)

def analyze_cached(lat, lon, km, max_scenes, progress=None):
    lat, lon, km, _ = check_location(lat, lon, km)          # refuse bad locations before touching the cache
    key = hashlib.md5(f'{lat:.4f},{lon:.4f},{km:g},{int(max_scenes)}'.encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f'{key}.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f: figs_json, text = pickle.load(f)
        if isinstance(figs_json, list) and len(figs_json) == len(MAP_TABS):
            return [go.Figure(json.loads(j)) for j in figs_json], text + '\n\n_(cached result)_'
    t0 = time.time()
    figs, text = analyze(lat, lon, km, max_scenes, progress)
    text += f'\n\n_Computed in {time.time() - t0:.0f} s._'
    with open(path, 'wb') as f: pickle.dump(([f.to_json() for f in figs], text), f)
    return figs, text

# pre-compute the demo location in the background so it is instant when someone clicks
DEMO = [(-23.0564, 14.6345, 3, 18)]
def _warm():
    for a in DEMO:
        try: analyze_cached(*a)
        except Exception as e: print('warm-up failed for', a, e)
threading.Thread(target=_warm, daemon=True).start()

# ----------------------------------------------------------------------------- interface
INTRO = """# Namib Lichen Explorer
Find a study site in a scientific paper, then map lichen fields, habitat suitability and **was-here** candidates
around it from Sentinel-2 imagery. Built for EECS E6893 (Columbia, Fall 2026) as a pilot for fieldwork at Gobabeb, Namibia."""

with gr.Blocks(title='Namib Lichen Explorer') as demo:
    gr.Markdown(INTRO)
    STATE = gr.State(pd.DataFrame())
    with gr.Tabs() as tabs:
        with gr.Tab('1 · From a paper', id='paper'):
            gr.Markdown('Paste a link to a paper (HTML or PDF) or upload a PDF. An LLM finds the study sites and quotes '
                        'the sentence they come from; the quote is checked against the paper and the coordinates are '
                        'converted in code. Only sites inside Namibia can be mapped.')
            with gr.Row():
                url = gr.Textbox(label='Paper URL (HTML or PDF)', value='https://pmc.ncbi.nlm.nih.gov/articles/PMC5663711/', scale=3)
                pdf = gr.File(label='…or upload a PDF', file_types=['.pdf'], scale=2)
            go1 = gr.Button('Extract sites', variant='primary')
            table = gr.Dataframe(label='Sites found', wrap=True)
            pick = gr.Dropdown(label='Map this site (Namibian sites only)', choices=[])
            to_map = gr.Button('Use this site in tab 2 →')
        with gr.Tab('2 · Map an area', id='map'):
            gr.Markdown('Enter a point **inside Namibia** (latitude negative, longitude positive), or pick one from tab 1. '
                        'Switch between the four maps with the tabs under the summary; hover over a map to read latitude/longitude and model values.')
            with gr.Row():
                lat = gr.Number(label='Latitude (°, south is negative)', value=-23.0564)
                lon = gr.Number(label='Longitude (°, east is positive)', value=14.6345)
            with gr.Row():
                km = gr.Slider(1, 10, value=3, step=1, label='Square size (km): area mapped around the point')
                ns = gr.Slider(6, 36, value=18, step=6, label='Max scenes: more is slower but more robust to cloud and fog')
            go2 = gr.Button('Make maps', variant='primary')
            summary = gr.Markdown()
            plots = []
            with gr.Tabs():
                for name in MAP_TABS:
                    with gr.Tab(name):
                        plots.append(gr.Plot(label=name, show_label=False))

    def do_pick(choice, df):
        if not choice or df is None or len(df) == 0: return gr.update(), gr.update()
        r = df.iloc[int(choice.split(':')[0])]
        return float(r.latitude), float(r.longitude)
    def do_map(a, b, c, n, progress=gr.Progress()):
        figs, text = analyze_cached(a, b, c, n, progress)
        return [text] + list(figs)

    go1.click(extract_sites, [url, pdf], [table, pick, STATE])
    pick.change(do_pick, [pick, STATE], [lat, lon])
    to_map.click(do_pick, [pick, STATE], [lat, lon]).then(lambda: gr.Tabs(selected='map'), None, tabs)
    go2.click(do_map, [lat, lon, km, ns], [summary] + plots)

if __name__ == '__main__':
    demo.queue(max_size=8).launch()
