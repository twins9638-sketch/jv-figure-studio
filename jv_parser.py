"""Universal J-V parser supporting both Simulator A (negative J) & Simulator B (positive J, Korean Date/Time),
Excel (.xlsx/.xls), ZIP archives, exact chronological Processing Order, smart auto-grouping, and keyword rules."""
import io
import os
import re
import glob
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import pandas as pd


def parse_header_datetime(date_str: str, time_str: str) -> Optional[float]:
    """Parse exact measurement timestamp from CSV Date/Time headers (supports Korean & English)."""
    if not date_str and not time_str:
        return None

    year = month = day = None
    if date_str:
        m_kr = re.search(r'(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일', date_str)
        if m_kr:
            year, month, day = map(int, m_kr.groups())
        else:
            m_iso = re.search(r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})', date_str)
            if m_iso:
                year, month, day = map(int, m_iso.groups())

    hour = minute = second = 0
    has_time = False
    if time_str:
        s = time_str.strip()
        is_pm = ('오후' in s) or ('PM' in s.upper())
        is_am = ('오전' in s) or ('AM' in s.upper())
        m_t = re.search(r'(\d{1,2}):(\d{2})(?::(\d{2}))?', s)
        if m_t:
            h = int(m_t.group(1))
            minute = int(m_t.group(2))
            second = int(m_t.group(3) or 0)
            if is_pm and h < 12:
                h += 12
            elif is_am and h == 12:
                h = 0
            hour = h
            has_time = True

    if year is not None:
        try:
            return datetime(year, month, day, hour, minute, second).timestamp()
        except ValueError:
            pass
    if has_time:
        return float(hour * 3600 + minute * 60 + second)
    return None


def extract_timestamp_from_name(filename: str) -> float:
    """Extract sortable timestamp from filename like [261218_094832] or YYYYMMDD_HHMMSS."""
    m = re.search(r'(\d{6})_(\d{6})', filename)
    if m:
        d6, t6 = m.groups()
        try:
            return datetime.strptime(f'20{d6}_{t6}', '%Y%m%d_%H%M%S').timestamp()
        except ValueError:
            pass
    m2 = re.search(r'(\d{8})[_-]?(\d{6})', filename)
    if m2:
        d8, t6 = m2.groups()
        try:
            return datetime.strptime(f'{d8}_{t6}', '%Y%m%d_%H%M%S').timestamp()
        except ValueError:
            pass
    return 0.0


def infer_group_and_cell(filename: str, rel_path: str = '') -> Tuple[str, str]:
    """Smart auto-detection of (group_name, cell_id) from filename or relative path."""
    bn = os.path.basename(filename)
    stem = os.path.splitext(bn)[0]

    # Pattern 1: `[GroupName]_G1C1#1_Dynamic-IV_[261218_094832]`
    m = re.match(r'^\[([^\]]+)\]_(.*?)_\[(\d+_\d+)\]', bn)
    if m:
        grp, cell_part, _ = m.groups()
        return grp.strip(), cell_part.split('_')[0].strip()

    # Pattern 2: Leading bracket `[GroupName]_...`
    m2 = re.match(r'^\[([^\]]+)\][_\-\s]*(.*)$', stem)
    if m2:
        grp, rest = m2.groups()
        cell = rest.split('_')[0].strip() if rest else stem
        return grp.strip(), cell

    # Pattern 3: Generic filename
    cleaned = re.sub(r'[_\-\s]*Dynamic[-_]?IV.*', '', stem, flags=re.IGNORECASE)
    cleaned = re.sub(r'[_\-\s]*\[?\d{6,8}[_-]\d{4,6}\]?$', '', cleaned)

    cell_match = re.search(r'[_\-\s]+((?:G\d+C\d+)?#\d+|cell\s*\d+|px\s*\d+|dev\s*\d+|\d{1,2})$', cleaned, flags=re.IGNORECASE)
    if cell_match:
        cell_id = cell_match.group(1).strip()
        grp_name = cleaned[:cell_match.start()].strip(' _-')
    else:
        cell_id = stem
        grp_name = cleaned.strip(' _-')

    if (not grp_name or grp_name == cell_id) and rel_path:
        parent = os.path.basename(os.path.dirname(rel_path)).strip()
        if parent and parent not in ('.', '/'):
            grp_name = parent

    return (grp_name or 'Ungrouped'), (cell_id or stem)


def infer_family(group_name: str) -> str:
    """Infer molecule/color family from group name."""
    g = group_name.strip()
    if not g:
        return 'Other'
    if g.lower().startswith('ref'):
        return g
    return g.split()[0]


def calc_jv_metrics(vs: np.ndarray, js_raw: np.ndarray) -> Dict[str, float]:
    """Compute Voc, Jsc, FF, PCE, Rs, Rsh from raw (V, J).
    Auto-detects whether photocurrent at V=0 is negative (4th-quadrant) or positive (1st-quadrant)."""
    order = np.argsort(vs)
    sv = vs[order]
    sj = js_raw[order].copy()

    # Estimate J at V = 0 (or closest to 0)
    idx_zero = int(np.argmin(np.abs(sv)))
    j0_est = float(sj[idx_zero])
    for k in range(len(sv) - 1):
        if sv[k] <= 0.0 <= sv[k + 1]:
            t = (0.0 - sv[k]) / (sv[k + 1] - sv[k]) if sv[k + 1] != sv[k] else 0.0
            j0_est = float(sj[k] + t * (sj[k + 1] - sj[k]))
            break

    # Detect 1st-quadrant convention (J(0) > 0 and J(Vmax) < J(0) or < 0)
    flipped = bool((j0_est > 0.5 and sj[-1] < j0_est * 0.5) or (j0_est > 0.1 and sj[-1] < 0.0))
    if flipped:
        sj = -sj

    # Jsc at V = 0 (positive magnitude)
    jsc = -float(sj[idx_zero])
    for k in range(len(sv) - 1):
        if sv[k] <= 0.0 <= sv[k + 1]:
            t = (0.0 - sv[k]) / (sv[k + 1] - sv[k]) if sv[k + 1] != sv[k] else 0.0
            jsc = -(sj[k] + t * (sj[k + 1] - sj[k]))
            break

    # Voc: highest V >= 0 crossing from J <= 0 to J > 0
    voc = 0.0
    crossings = []
    for k in range(len(sv) - 1):
        if sv[k + 1] >= 0.0 and sj[k] <= 0.0 and sj[k + 1] > 0.0:
            t = (0.0 - sj[k]) / (sj[k + 1] - sj[k])
            vc = sv[k] + t * (sv[k + 1] - sv[k])
            if vc >= 0.0:
                crossings.append(float(vc))
    if crossings:
        voc = crossings[-1]

    # Pmax in power generation quadrant (V > 0, J < 0)
    mask = (sv > 0.0) & (sj < 0.0)
    pmax = float(np.max(-sv[mask] * sj[mask])) if np.any(mask) else 0.0
    ff = (pmax / (voc * jsc) * 100.0) if (voc > 1e-4 and jsc > 1e-4) else 0.0

    # Rsh near V = 0 (Ohm*cm^2)
    rsh_cm2 = np.nan
    k0 = max(0, idx_zero - 1)
    k1 = min(len(sv) - 1, idx_zero + 2)
    if k1 > k0:
        dJ = sj[k1] - sj[k0]
        dV = sv[k1] - sv[k0]
        if abs(dJ) > 1e-9:
            rsh_cm2 = abs(dV / (dJ * 1e-3))

    # Rs near Voc (Ohm*cm^2)
    rs_cm2 = np.nan
    if voc > 0.05:
        idx_v = int(np.argmin(np.abs(sv - voc)))
        k0 = max(0, idx_v - 1)
        k1 = min(len(sv) - 1, idx_v + 1)
        if k1 > k0:
            dJ = sj[k1] - sj[k0]
            dV = sv[k1] - sv[k0]
            if abs(dJ) > 1e-9:
                rs_cm2 = abs(dV / (dJ * 1e-3))

    return {
        'PCE': pmax,
        'Jsc': float(jsc),
        'Voc': float(voc),
        'FF': float(ff),
        'Rs_cm2': float(rs_cm2) if np.isfinite(rs_cm2) else np.nan,
        'Rsh_cm2': float(rsh_cm2) if np.isfinite(rsh_cm2) else np.nan,
        'flipped_sign': flipped,
    }


def _build_record_from_vj(
    V_arr: np.ndarray,
    J_arr: np.ndarray,
    filename: str,
    rel_path: str,
    meta: Dict[str, Any],
    mtime: float,
    T_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Split a V, J sweep into Reverse/Forward curves and assemble a normalized record."""
    if len(V_arr) < 4:
        return {}

    min_idx = int(np.argmin(V_arr))
    max_idx = int(np.argmax(V_arr))

    if 2 <= min_idx <= len(V_arr) - 3:
        # Handle duplicate Vmin turning row (e.g. 260508 format has two 0.000 V rows)
        rev_end = min_idx + 1
        fwd_start = min_idx + 1 if (min_idx + 1 < len(V_arr) and abs(V_arr[min_idx + 1] - V_arr[min_idx]) < 1e-6) else min_idx
        rev_V, rev_J_raw = V_arr[:rev_end], J_arr[:rev_end]
        fwd_V, fwd_J_raw = V_arr[fwd_start:], J_arr[fwd_start:]
    elif 2 <= max_idx <= len(V_arr) - 3:
        fwd_end = max_idx + 1
        rev_start = max_idx + 1 if (max_idx + 1 < len(V_arr) and abs(V_arr[max_idx + 1] - V_arr[max_idx]) < 1e-6) else max_idx
        fwd_V, fwd_J_raw = V_arr[:fwd_end], J_arr[:fwd_end]
        rev_V, rev_J_raw = V_arr[rev_start:], J_arr[rev_start:]
    else:
        rev_V, rev_J_raw = V_arr, J_arr
        fwd_V, fwd_J_raw = V_arr, J_arr

    m_rev = calc_jv_metrics(rev_V, rev_J_raw)
    m_fwd = calc_jv_metrics(fwd_V, fwd_J_raw)

    # Infer scan rate from Timestamps if missing from header
    scan_rate = meta.get('scan_rate', np.nan)
    if (pd.isna(scan_rate) or scan_rate <= 0) and T_arr is not None and len(T_arr) == len(V_arr):
        dv = np.abs(np.diff(V_arr))
        dt = np.diff(T_arr)
        valid = (dt > 1e-5) & (dv > 1e-5)
        if np.any(valid):
            sr_est = float(np.median((dv[valid] / dt[valid]) * 1000.0))
            if np.isfinite(sr_est) and sr_est < 1e6:
                scan_rate = sr_est

    rev_J_plot = rev_J_raw.copy() if m_rev.get('flipped_sign') else -rev_J_raw
    fwd_J_plot = fwd_J_raw.copy() if m_fwd.get('flipped_sign') else -fwd_J_raw

    grp, cell = infer_group_and_cell(filename, rel_path)
    family = infer_family(grp)

    # Prefer exact Date+Time header inside CSV (works identically on Cloud uploads & Local!), fallback to mtime / filename
    hdr_ts = parse_header_datetime(meta.get('date', ''), meta.get('time', ''))
    fn_ts = extract_timestamp_from_name(filename)
    if hdr_ts is not None and hdr_ts > 1e8:
        sort_ts = hdr_ts
    elif mtime > 0:
        sort_ts = mtime
    elif fn_ts > 0 and hdr_ts is not None:
        sort_ts = (fn_ts // 86400) * 86400 + hdr_ts
    elif fn_ts > 0:
        sort_ts = fn_ts
    elif hdr_ts is not None:
        sort_ts = hdr_ts
    else:
        sort_ts = 0.0

    return {
        'file': os.path.basename(filename),
        'rel_path': rel_path or os.path.basename(filename),
        'auto_group': grp,
        'group': grp,
        'family': family,
        'cell': cell,
        'mtime': float(sort_ts),
        'date_str': meta.get('date', ''),
        'time_str': meta.get('time', ''),
        'scan_rate': float(scan_rate) if pd.notna(scan_rate) else np.nan,
        'rev': m_rev,
        'fwd': m_fwd,
        'rev_V': rev_V,
        'rev_J': rev_J_plot,
        'fwd_V': fwd_V,
        'fwd_J': fwd_J_plot,
    }


def parse_csv_bytes(data: bytes, filename: str, rel_path: str = '', mtime: float = 0.0) -> Dict[str, Any]:
    """Parse a J-V CSV from raw bytes (works for Simulator A, Simulator B, and generic CSVs)."""
    text = None
    for enc in ('utf-8-sig', 'cp949', 'euc-kr', 'latin-1'):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode('utf-8', errors='replace')

    lines = text.splitlines()
    meta: Dict[str, Any] = {'date': '', 'time': '', 'target': '', 'scan_rate': np.nan}
    data_start = None
    footer_start = None
    v_col, j_col, t_col = 0, 1, None

    for i, l in enumerate(lines):
        ls = l.strip()
        if ls.startswith('Date,'):
            meta['date'] = ls.split(',', 1)[1].strip()
        elif ls.startswith('Time,'):
            meta['time'] = ls.split(',', 1)[1].strip()
        elif ls.startswith('Target,'):
            meta['target'] = ls.split(',', 1)[1].strip()
        elif ls.startswith('Scan Rate'):
            try:
                meta['scan_rate'] = float(ls.split(',', 1)[1].strip())
            except ValueError:
                pass
        elif ls.startswith('*,P max') or ls.startswith('Reverse,'):
            if footer_start is None:
                footer_start = i
        elif data_start is None:
            low = ls.lower()
            if ('voltage' in low or low.startswith('v,') or low.startswith('v(')) and ('current' in low or 'j(' in low or ',j' in low):
                hdrs = [h.strip().lower() for h in ls.split(',')]
                for ci, h in enumerate(hdrs):
                    if 'voltage' in h or h in ('v', 'v(v)', 'v (v)'):
                        v_col = ci
                        break
                for ci, h in enumerate(hdrs):
                    if 'current density' in h or 'ma/cm' in h or h in ('j', 'j(ma/cm2)', 'j (ma/cm2)'):
                        j_col = ci
                        break
                for ci, h in enumerate(hdrs):
                    if 'timestamp' in h or h == 'time (sec)':
                        t_col = ci
                        break
                data_start = i + 1

    if data_start is None:
        for i, l in enumerate(lines):
            parts = [p.strip() for p in re.split(r'[,\t;]', l.strip()) if p.strip()]
            if len(parts) >= 2:
                try:
                    float(parts[0]); float(parts[1])
                    data_start = i
                    break
                except ValueError:
                    continue

    if data_start is None:
        return {}

    V, J, T = [], [], []
    end_idx = footer_start if footer_start is not None else len(lines)
    for l in lines[data_start:end_idx]:
        ls = l.strip()
        if not ls:
            continue
        parts = [p.strip() for p in re.split(r'[,\t;]', ls)]
        if len(parts) <= max(v_col, j_col):
            continue
        try:
            vf = float(parts[v_col])
            jf = float(parts[j_col])
            V.append(vf)
            J.append(jf)
            if t_col is not None and len(parts) > t_col:
                try:
                    T.append(float(parts[t_col]))
                except ValueError:
                    T.append(np.nan)
        except ValueError:
            continue

    T_arr = np.asarray(T, dtype=float) if (t_col is not None and len(T) == len(V)) else None
    return _build_record_from_vj(np.asarray(V, dtype=float), np.asarray(J, dtype=float), filename, rel_path, meta, mtime, T_arr=T_arr)


def parse_excel_bytes(data: bytes, filename: str, rel_path: str = '', mtime: float = 0.0) -> List[Dict[str, Any]]:
    """Parse J-V curve(s) from an Excel (.xlsx/.xls) file."""
    records: List[Dict[str, Any]] = []
    bio = io.BytesIO(data)
    try:
        xl = pd.ExcelFile(bio)
    except Exception:
        return records

    for sheet_name in xl.sheet_names:
        try:
            raw_df = xl.parse(sheet_name, header=None)
        except Exception:
            continue
        if raw_df.empty:
            continue

        meta: Dict[str, Any] = {'date': '', 'time': '', 'target': '', 'scan_rate': np.nan}
        header_row = None
        v_col, j_col = 0, 1

        for r_idx in range(min(30, len(raw_df))):
            row_vals = [str(x).strip() if pd.notna(x) else '' for x in raw_df.iloc[r_idx].tolist()]
            if not row_vals:
                continue
            k0 = row_vals[0].lower()
            if k0 == 'date' and len(row_vals) > 1:
                meta['date'] = row_vals[1]
            elif k0 == 'time' and len(row_vals) > 1:
                meta['time'] = row_vals[1]
            elif k0.startswith('scan rate') and len(row_vals) > 1:
                try:
                    meta['scan_rate'] = float(row_vals[1])
                except ValueError:
                    pass
            joined = ' '.join(row_vals).lower()
            if ('voltage' in joined or any(v in ('v', 'v (v)', 'v(v)') for v in [c.lower() for c in row_vals])) and (
                'current' in joined or 'ma/cm' in joined or any(v in ('j', 'j (ma/cm2)', 'j(ma/cm2)') for v in [c.lower() for c in row_vals])
            ):
                for ci, cell_txt in enumerate(row_vals):
                    cl = cell_txt.lower()
                    if 'voltage' in cl or cl in ('v', 'v (v)', 'v(v)'):
                        v_col = ci
                        break
                for ci, cell_txt in enumerate(row_vals):
                    cl = cell_txt.lower()
                    if 'current density' in cl or 'ma/cm' in cl or cl in ('j', 'j (ma/cm2)', 'j(ma/cm2)'):
                        j_col = ci
                        break
                header_row = r_idx
                break

        start_r = (header_row + 1) if header_row is not None else 0
        V, J = [], []
        for r_idx in range(start_r, len(raw_df)):
            row = raw_df.iloc[r_idx]
            if max(v_col, j_col) >= len(row):
                continue
            v_val, j_val = row.iloc[v_col], row.iloc[j_col]
            if isinstance(v_val, str) and (v_val.strip().startswith('*') or v_val.strip().lower() in ('reverse', 'forward')):
                break
            try:
                vf = float(v_val)
                jf = float(j_val)
                if np.isfinite(vf) and np.isfinite(jf):
                    V.append(vf)
                    J.append(jf)
            except (ValueError, TypeError):
                continue

        if len(V) >= 4:
            eff_name = filename if len(xl.sheet_names) == 1 else f"{os.path.splitext(filename)[0]}_{sheet_name}.xlsx"
            rec = _build_record_from_vj(np.asarray(V, dtype=float), np.asarray(J, dtype=float), eff_name, rel_path, meta, mtime)
            if rec:
                records.append(rec)

    return records


def _parse_file_item(item: Tuple[str, str, bytes, float]) -> List[Dict[str, Any]]:
    fname, rel_path, data, mtime = item
    ext = os.path.splitext(fname)[1].lower()
    if ext == '.csv':
        rec = parse_csv_bytes(data, fname, rel_path, mtime)
        return [rec] if rec else []
    elif ext in ('.xlsx', '.xls'):
        return parse_excel_bytes(data, fname, rel_path, mtime)
    return []


def _records_to_dataframe(raw_records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Sort ALL records strictly chronologically (earliest -> latest), assign Processing_Order 1..N, and build DataFrame."""
    if not raw_records:
        return pd.DataFrame(), [], []

    # Sort all pixels oldest -> newest (tie-break by filename)
    raw_records = sorted(raw_records, key=lambda r: (r['mtime'], r['file']))

    grp_min_time: Dict[str, float] = {}
    for po, r in enumerate(raw_records, start=1):
        r['processing_order'] = po
        g = r['group']
        if g not in grp_min_time or r['mtime'] < grp_min_time[g]:
            grp_min_time[g] = r['mtime']
    chrono_groups = sorted(grp_min_time.keys(), key=lambda g: (grp_min_time[g], g))

    rows = []
    for idx, r in enumerate(raw_records):
        row = {
            'rec_idx': idx,
            'Processing_Order': r['processing_order'],
            'file': r['file'],
            'rel_path': r['rel_path'],
            'auto_group': r['auto_group'],
            'group': r['group'],
            'family': r['family'],
            'cell': r['cell'],
            'date_str': r.get('date_str', ''),
            'time_str': r['time_str'],
            'mtime': r['mtime'],
            'scan_rate': r['scan_rate'],
        }
        for scan_key in ('rev', 'fwd'):
            m = r[scan_key]
            pce, jsc, voc, ff = m['PCE'], m['Jsc'], m['Voc'], m['FF']
            glitch = ''
            if jsc <= 0.0:
                glitch = 'shorted'
            elif ff > 100.0:
                glitch = 'probe_drop_0V'
            elif pce < 1e-4 and jsc < 0.01:
                glitch = 'open_circuit'

            row[f'{scan_key}_PCE_raw'] = pce
            row[f'{scan_key}_Jsc_raw'] = jsc
            row[f'{scan_key}_Voc_raw'] = voc
            row[f'{scan_key}_FF_raw'] = ff
            row[f'{scan_key}_Rs'] = m['Rs_cm2']
            row[f'{scan_key}_Rsh'] = m['Rsh_cm2']
            row[f'{scan_key}_glitch'] = glitch

        rev_pce = row['rev_PCE_raw']
        fwd_pce = row['fwd_PCE_raw']
        row['HI_pct'] = (rev_pce - fwd_pce) / rev_pce * 100.0 if rev_pce > 0.1 else np.nan
        rows.append(row)

    return pd.DataFrame(rows), raw_records, chrono_groups


def load_folder_dataset(folder: str) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Load all .csv, .xlsx, .xls files in a local folder."""
    patterns = ['*.csv', '*.xlsx', '*.xls']
    paths: List[str] = []
    for pat in patterns:
        paths.extend(glob.glob(os.path.join(folder, pat)))
    paths = sorted(p for p in paths if not os.path.basename(p).startswith('~$'))
    if not paths:
        return pd.DataFrame(), [], []

    def read_local(p: str) -> Tuple[str, str, bytes, float]:
        with open(p, 'rb') as fh:
            return os.path.basename(p), os.path.relpath(p, folder), fh.read(), os.path.getmtime(p)

    with ThreadPoolExecutor(max_workers=16) as ex:
        items = list(ex.map(read_local, paths))
        nested = list(ex.map(_parse_file_item, items))

    raw_records = [rec for sub in nested for rec in sub]
    return _records_to_dataframe(raw_records)


def load_uploaded_files(uploaded_items: List[Tuple[str, bytes]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Load multiple uploaded .csv, .xlsx, .xls, and .zip files entirely in memory."""
    file_items: List[Tuple[str, str, bytes, float]] = []

    for fname, raw_bytes in uploaded_items:
        ext = os.path.splitext(fname)[1].lower()
        if ext == '.zip':
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        zname = info.filename
                        bn = os.path.basename(zname)
                        if not bn or bn.startswith('.') or bn.startswith('~$') or '__MACOSX' in zname:
                            continue
                        zext = os.path.splitext(bn)[1].lower()
                        if zext not in ('.csv', '.xlsx', '.xls'):
                            continue
                        try:
                            ts = datetime(*info.date_time).timestamp()
                        except Exception:
                            ts = 0.0
                        file_items.append((bn, zname, zf.read(info), ts))
            except zipfile.BadZipFile:
                continue
        elif ext in ('.csv', '.xlsx', '.xls'):
            if not os.path.basename(fname).startswith('~$'):
                file_items.append((os.path.basename(fname), fname, raw_bytes, 0.0))

    if not file_items:
        return pd.DataFrame(), [], []

    with ThreadPoolExecutor(max_workers=12) as ex:
        nested = list(ex.map(_parse_file_item, file_items))

    raw_records = [rec for sub in nested for rec in sub]
    return _records_to_dataframe(raw_records)


def parse_po_range_groups(input_str: str) -> Dict[str, List[int]]:
    """Parse Processing Order group expressions matching Script 3 syntax:
    - '(5, 5, 5)' -> {'1-5': [1..5], '6-10': [6..10], '11-15': [11..15]}
    - '1-5, 6-10, 12(4)' -> {'1-5': [1..5], '6-10': [6..10], '12-15': [12..15]}
    - 'Ref:1-5, Opt:6-10' -> custom named PO ranges!
    """
    groups: Dict[str, List[int]] = {}
    s = input_str.strip()
    if not s:
        return groups

    if s.startswith('(') and s.endswith(')'):
        try:
            sizes = [int(x.strip()) for x in s[1:-1].split(',') if x.strip()]
            cur = 1
            for sz in sizes:
                if sz <= 0:
                    continue
                end = cur + sz - 1
                groups[f'{cur}-{end}'] = list(range(cur, end + 1))
                cur = end + 1
            return groups
        except ValueError:
            return {}

    for part in [p.strip() for p in s.split(',') if p.strip()]:
        custom_name = None
        expr = part
        if ':' in part:
            custom_name, expr = [x.strip() for x in part.split(':', 1)]

        m_ns = re.match(r'^(\d+)\((\d+)\)$', expr)
        if m_ns:
            st_n, sz = int(m_ns.group(1)), int(m_ns.group(2))
            en_n = st_n + sz - 1
            groups[custom_name or f'{st_n}-{en_n}'] = list(range(st_n, en_n + 1))
            continue

        m_rng = re.match(r'^(\d+)\s*[-~]\s*(\d+)$', expr)
        if m_rng:
            a, b = int(m_rng.group(1)), int(m_rng.group(2))
            if a > b:
                a, b = b, a
            groups[custom_name or f'{a}-{b}'] = list(range(a, b + 1))
            continue

        if expr.isdigit():
            n = int(expr)
            groups[custom_name or str(n)] = [n]

    return groups


def parse_po_selection(text: str) -> List[int]:
    """Parse PO number/range selection string like '1-5, 8, 10~12' into sorted unique ints."""
    nums = set()
    for p in re.split(r'[,\s;/]+', text.strip()):
        if not p:
            continue
        if '-' in p or '~' in p:
            parts = re.split(r'[-~]', p)
            if len(parts) == 2:
                m1 = re.search(r'\d+', parts[0])
                m2 = re.search(r'\d+', parts[1])
                if m1 and m2:
                    a, b = int(m1.group()), int(m2.group())
                    if a > b:
                        a, b = b, a
                    nums.update(range(a, b + 1))
        else:
            m = re.search(r'\d+', p)
            if m:
                nums.add(int(m.group()))
    return sorted(nums)


def apply_po_groups(
    df: pd.DataFrame,
    records: List[Dict[str, Any]],
    po_expr: str,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Group dataframe rows by Processing_Order ranges (Script 3 style)."""
    po_groups = parse_po_range_groups(po_expr)
    if not po_groups:
        return pd.DataFrame(), list(records), []

    po_to_group = {po: gname for gname, pos in po_groups.items() for po in pos}
    new_df = df.copy()
    new_recs = [dict(r) for r in records]
    keep_mask = []
    for i, row in new_df.iterrows():
        po = int(row['Processing_Order'])
        if po in po_to_group:
            gname = po_to_group[po]
            new_df.at[i, 'group'] = gname
            new_df.at[i, 'family'] = gname
            rec_i = int(row['rec_idx'])
            new_recs[rec_i]['group'] = gname
            new_recs[rec_i]['family'] = gname
            keep_mask.append(True)
        else:
            keep_mask.append(False)

    new_df = new_df[keep_mask].copy()
    present = [g for g in po_groups.keys() if g in set(new_df['group'].tolist())]
    return new_df, new_recs, present


def apply_keyword_rules(
    df: pd.DataFrame,
    records: List[Dict[str, Any]],
    rules: List[Dict[str, str]],
    keep_unmatched: bool = True,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Apply user-defined keyword -> (category, family) mapping rules on filenames/paths."""
    valid_rules = [
        {
            'tokens': [t.strip().lower() for t in str(r.get('keyword', '')).split(',') if t.strip()],
            'category': str(r.get('category', '')).strip(),
            'family': str(r.get('family', '')).strip(),
        }
        for r in rules
        if str(r.get('keyword', '')).strip() and str(r.get('category', '')).strip()
    ]

    if not valid_rules:
        grp_min = df.groupby('group')['mtime'].min().to_dict()
        ordered = sorted(grp_min.keys(), key=lambda g: (grp_min[g], g))
        return df.copy(), list(records), ordered

    new_df = df.copy()
    new_recs = [dict(r) for r in records]
    keep_mask = []
    rule_order_map: Dict[str, int] = {}
    for idx_r, vr in enumerate(valid_rules):
        if vr['category'] not in rule_order_map:
            rule_order_map[vr['category']] = idx_r

    for i, row in new_df.iterrows():
        haystack = f"{row['rel_path']} {row['file']}".lower()
        matched_rule = None
        for vr in valid_rules:
            if all(tok in haystack for tok in vr['tokens']):
                matched_rule = vr
                break

        rec_i = int(row['rec_idx'])
        if matched_rule is not None:
            cat = matched_rule['category']
            fam = matched_rule['family'] if matched_rule['family'] else infer_family(cat)
            new_df.at[i, 'group'] = cat
            new_df.at[i, 'family'] = fam
            new_recs[rec_i]['group'] = cat
            new_recs[rec_i]['family'] = fam
            keep_mask.append(True)
        else:
            keep_mask.append(bool(keep_unmatched))

    new_df = new_df[keep_mask].copy()
    if new_df.empty:
        return new_df, new_recs, []

    present_groups = list(dict.fromkeys(new_df['group'].tolist()))
    grp_min = new_df.groupby('group')['mtime'].min().to_dict()
    matched_cats = sorted([g for g in present_groups if g in rule_order_map], key=lambda g: rule_order_map[g])
    unmatched_cats = sorted([g for g in present_groups if g not in rule_order_map], key=lambda g: (grp_min[g], g))
    return new_df, new_recs, matched_cats + unmatched_cats


def apply_clean_filters(
    df: pd.DataFrame,
    scan: str = 'rev',
    clamp_shorted: bool = True,
    omit_ff_over_100: bool = True,
    drop_dead_pixels: bool = False,
) -> pd.DataFrame:
    """Return copy of df with active PCE/Jsc/Voc/FF columns cleaned according to user toggles."""
    out = df.copy()
    if out.empty:
        for c in ('PCE', 'Jsc', 'Voc', 'FF', 'Rs', 'Rsh', 'glitch'):
            out[c] = []
        return out

    pce = out[f'{scan}_PCE_raw'].astype(float).copy()
    jsc = out[f'{scan}_Jsc_raw'].astype(float).copy()
    voc = out[f'{scan}_Voc_raw'].astype(float).copy()
    ff = out[f'{scan}_FF_raw'].astype(float).copy()

    if clamp_shorted:
        short_mask = jsc <= 0.0
        pce[short_mask] = 0.0
        jsc[short_mask] = 0.0
        voc[short_mask] = 0.0
        ff[short_mask] = 0.0

    if omit_ff_over_100:
        bad_ff = ff > 100.0
        jsc[bad_ff] = np.nan
        ff[bad_ff] = np.nan

    out['PCE'] = pce
    out['Jsc'] = jsc
    out['Voc'] = voc
    out['FF'] = ff
    out['Rs'] = out[f'{scan}_Rs']
    out['Rsh'] = out[f'{scan}_Rsh']
    out['glitch'] = out[f'{scan}_glitch']

    if drop_dead_pixels:
        out = out[(out['PCE'] > 0.01) | out['PCE'].isna()].copy()

    return out
