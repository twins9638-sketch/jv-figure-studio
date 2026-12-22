"""Universal J-V parser supporting Dynamic-IV CSV, Excel (.xlsx/.xls), ZIP archives,
smart auto-grouping, and custom keyword-to-category mapping rules."""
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


def extract_timestamp_from_name(filename: str) -> float:
    """Extract sortable timestamp from filename like [261218_094832] or YYYYMMDD_HHMMSS."""
    m = re.search(r'(\d{6})_(\d{6})', filename)
    if m:
        d6, t6 = m.groups()
        try:
            dt = datetime.strptime(f'20{d6}_{t6}', '%Y%m%d_%H%M%S')
            return dt.timestamp()
        except ValueError:
            pass
    m2 = re.search(r'(\d{8})[_-]?(\d{6})', filename)
    if m2:
        d8, t6 = m2.groups()
        try:
            dt = datetime.strptime(f'{d8}_{t6}', '%Y%m%d_%H%M%S')
            return dt.timestamp()
        except ValueError:
            pass
    return 0.0


def parse_time_str_to_seconds(time_str: str) -> Optional[float]:
    """Convert 'AM 09:48:56' or '09:48:56' into seconds since midnight for sorting."""
    if not time_str:
        return None
    s = time_str.strip()
    for fmt in ('%p %I:%M:%S', '%I:%M:%S %p', '%H:%M:%S', '%p %I:%M', '%H:%M'):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.hour * 3600 + dt.minute * 60 + dt.second
        except ValueError:
            continue
    # Handle Korean 오전/오후
    s_en = s.replace('오전', 'AM').replace('오후', 'PM')
    for fmt in ('%p %I:%M:%S', '%I:%M:%S %p'):
        try:
            dt = datetime.strptime(s_en, fmt)
            return dt.hour * 3600 + dt.minute * 60 + dt.second
        except ValueError:
            continue
    return None


def infer_group_and_cell(filename: str, rel_path: str = '') -> Tuple[str, str]:
    """Smart auto-detection of (group_name, cell_id) from filename or relative path."""
    bn = os.path.basename(filename)
    stem = os.path.splitext(bn)[0]

    # Pattern 1: Standard Dynamic-IV format `[GroupName]_G1C1#1_Dynamic-IV_[261218_094832]`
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

    # Pattern 3: Generic filename -> strip trailing Dynamic-IV, timestamps, pixel/cell numbers
    cleaned = re.sub(r'[_\-\s]*Dynamic[-_]?IV.*', '', stem, flags=re.IGNORECASE)
    cleaned = re.sub(r'[_\-\s]*\[?\d{6,8}[_-]\d{4,6}\]?$', '', cleaned)

    # Extract trailing cell/pixel token like _#1, _G1C1#2, _cell3, _px4, _01
    cell_match = re.search(r'[_\-\s]+((?:G\d+C\d+)?#\d+|cell\s*\d+|px\s*\d+|dev\s*\d+|\d{1,2})$', cleaned, flags=re.IGNORECASE)
    if cell_match:
        cell_id = cell_match.group(1).strip()
        grp_name = cleaned[:cell_match.start()].strip(' _-')
    else:
        cell_id = stem
        grp_name = cleaned.strip(' _-')

    # If group name became empty or identical to cell, try parent directory inside ZIP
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
    """Compute Voc, Jsc, FF, PCE, Rs, Rsh from raw (V, J) where power generation is J_raw < 0 for V > 0.
    Auto-detects if J sign is already inverted (positive photocurrent at V=0)."""
    order = np.argsort(vs)
    sv = vs[order]
    sj = js_raw[order].copy()

    # Auto-detect sign convention: if J(0) > 1.0 and J(Vmax) < 0, file already uses positive-photocurrent sign -> flip to standard diode sign
    j0_est = 0.0
    for k in range(len(sv) - 1):
        if sv[k] <= 0.0 <= sv[k + 1]:
            t = (0.0 - sv[k]) / (sv[k + 1] - sv[k]) if sv[k + 1] != sv[k] else 0.0
            j0_est = sj[k] + t * (sj[k + 1] - sj[k])
            break
    if j0_est > 1.0 and sj[-1] < 0.0:
        sj = -sj

    # Jsc at V = 0 (positive magnitude)
    jsc = 0.0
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

    # Pmax in 4th quadrant (V > 0, J < 0)
    mask = (sv > 0.0) & (sj < 0.0)
    pmax = float(np.max(-sv[mask] * sj[mask])) if np.any(mask) else 0.0
    ff = (pmax / (voc * jsc) * 100.0) if (voc > 1e-4 and jsc > 1e-4) else 0.0

    # Rsh near V = 0 (Ohm*cm^2)
    rsh_cm2 = np.nan
    for k in range(len(sv) - 1):
        if sv[k] <= 0.0 <= sv[k + 1]:
            k0 = max(0, k - 1)
            k1 = min(len(sv) - 1, k + 2)
            dJ = sj[k1] - sj[k0]
            dV = sv[k1] - sv[k0]
            if abs(dJ) > 1e-9:
                rsh_cm2 = abs(dV / (dJ * 1e-3))
            break

    # Rs near Voc (Ohm*cm^2)
    rs_cm2 = np.nan
    if voc > 0.05:
        idx_v = int(np.argmin(np.abs(sv - voc)))
        k0 = max(0, idx_v - 1)
        k1 = min(len(sv) - 1, idx_v + 1)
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
        'flipped_sign': bool(j0_est > 1.0 and js_raw[order][-1] < 0.0),
    }


def _build_record_from_vj(
    V_arr: np.ndarray,
    J_arr: np.ndarray,
    filename: str,
    rel_path: str,
    meta: Dict[str, Any],
    mtime: float,
) -> Dict[str, Any]:
    """Split a V, J sweep into Reverse/Forward curves and assemble a normalized record."""
    if len(V_arr) < 4:
        return {}

    # Detect turning point (reverse + forward) vs single sweep
    min_idx = int(np.argmin(V_arr))
    max_idx = int(np.argmax(V_arr))

    if 2 <= min_idx <= len(V_arr) - 3:
        # High -> Low -> High (Reverse then Forward)
        rev_V, rev_J_raw = V_arr[:min_idx + 1], J_arr[:min_idx + 1]
        fwd_V, fwd_J_raw = V_arr[min_idx:], J_arr[min_idx:]
    elif 2 <= max_idx <= len(V_arr) - 3:
        # Low -> High -> Low (Forward then Reverse)
        fwd_V, fwd_J_raw = V_arr[:max_idx + 1], J_arr[:max_idx + 1]
        rev_V, rev_J_raw = V_arr[max_idx:], J_arr[max_idx:]
    else:
        # Single-direction sweep -> populate both Rev and Fwd identically
        rev_V, rev_J_raw = V_arr, J_arr
        fwd_V, fwd_J_raw = V_arr, J_arr

    m_rev = calc_jv_metrics(rev_V, rev_J_raw)
    m_fwd = calc_jv_metrics(fwd_V, fwd_J_raw)

    # Convert curves to 1st-quadrant photovoltaic convention (Jsc > 0 at V=0)
    rev_J_plot = rev_J_raw.copy() if m_rev.get('flipped_sign') else -rev_J_raw
    fwd_J_plot = fwd_J_raw.copy() if m_fwd.get('flipped_sign') else -fwd_J_raw

    grp, cell = infer_group_and_cell(filename, rel_path)
    family = infer_family(grp)

    # Best chronological sort key: explicit mtime if >0, else Time header, else filename timestamp
    sort_ts = mtime
    if sort_ts <= 0:
        fn_ts = extract_timestamp_from_name(filename)
        t_sec = parse_time_str_to_seconds(meta.get('time', ''))
        if fn_ts > 0 and t_sec is not None:
            # Combine date from fn_ts with exact time from header
            day_base = (fn_ts // 86400) * 86400
            sort_ts = day_base + t_sec
        elif fn_ts > 0:
            sort_ts = fn_ts
        elif t_sec is not None:
            sort_ts = t_sec

    return {
        'file': os.path.basename(filename),
        'rel_path': rel_path or os.path.basename(filename),
        'auto_group': grp,
        'group': grp,
        'family': family,
        'cell': cell,
        'mtime': float(sort_ts),
        'time_str': meta.get('time', ''),
        'scan_rate': meta.get('scan_rate', np.nan),
        'rev': m_rev,
        'fwd': m_fwd,
        'rev_V': rev_V,
        'rev_J': rev_J_plot,
        'fwd_V': fwd_V,
        'fwd_J': fwd_J_plot,
    }


def parse_csv_bytes(data: bytes, filename: str, rel_path: str = '', mtime: float = 0.0) -> Dict[str, Any]:
    """Parse a J-V CSV from raw bytes (works for both local files and cloud uploads)."""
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
    v_col, j_col = 0, 1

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
                data_start = i + 1

    # Fallback: find first numeric 2-column row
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

    V, J = [], []
    end_idx = footer_start if footer_start is not None else len(lines)
    for l in lines[data_start:end_idx]:
        ls = l.strip()
        if not ls:
            continue
        parts = [p.strip() for p in re.split(r'[,\t;]', ls)]
        if len(parts) <= max(v_col, j_col):
            continue
        try:
            V.append(float(parts[v_col]))
            J.append(float(parts[j_col]))
        except ValueError:
            continue

    return _build_record_from_vj(np.asarray(V, dtype=float), np.asarray(J, dtype=float), filename, rel_path, meta, mtime)


def parse_excel_bytes(data: bytes, filename: str, rel_path: str = '', mtime: float = 0.0) -> List[Dict[str, Any]]:
    """Parse J-V curve(s) from an Excel (.xlsx/.xls) file. Supports single-sheet and multi-sheet workbooks."""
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
            if k0 == 'time' and len(row_vals) > 1:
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
            # If workbook has multiple sheets, append sheet name to distinguish pixels
            eff_name = filename if len(xl.sheet_names) == 1 else f"{os.path.splitext(filename)[0]}_{sheet_name}.xlsx"
            rec = _build_record_from_vj(np.asarray(V, dtype=float), np.asarray(J, dtype=float), eff_name, rel_path, meta, mtime)
            if rec:
                records.append(rec)

    return records


def _parse_file_item(item: Tuple[str, str, bytes, float]) -> List[Dict[str, Any]]:
    """Parse one (filename, rel_path, raw_bytes, mtime) entry."""
    fname, rel_path, data, mtime = item
    ext = os.path.splitext(fname)[1].lower()
    if ext == '.csv':
        rec = parse_csv_bytes(data, fname, rel_path, mtime)
        return [rec] if rec else []
    elif ext in ('.xlsx', '.xls'):
        return parse_excel_bytes(data, fname, rel_path, mtime)
    return []


def _records_to_dataframe(raw_records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Build normalized DataFrame and chronological group ordering from parsed records."""
    if not raw_records:
        return pd.DataFrame(), [], []

    grp_min_time: Dict[str, float] = {}
    for r in raw_records:
        g = r['group']
        if g not in grp_min_time or r['mtime'] < grp_min_time[g]:
            grp_min_time[g] = r['mtime']
    chrono_groups = sorted(grp_min_time.keys(), key=lambda g: (grp_min_time[g], g))

    rows = []
    for idx, r in enumerate(raw_records):
        row = {
            'rec_idx': idx,
            'file': r['file'],
            'rel_path': r['rel_path'],
            'auto_group': r['auto_group'],
            'group': r['group'],
            'family': r['family'],
            'cell': r['cell'],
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
    """Load all .csv, .xlsx, .xls files in a local folder (non-recursive + 1 level safe)."""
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
                        # Decode Korean filenames in Windows ZIPs cleanly if needed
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


def apply_keyword_rules(
    df: pd.DataFrame,
    records: List[Dict[str, Any]],
    rules: List[Dict[str, str]],
    keep_unmatched: bool = True,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Apply user-defined keyword -> (category, family) mapping rules on filenames/paths.

    Each rule dict has:
      - 'keyword': substring or comma-separated AND keywords (case-insensitive)
      - 'category': assigned group name
      - 'family': optional color/family name (defaults to infer_family(category))

    Rules are evaluated top-to-bottom; first matching rule wins.
    """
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

    # Order: matched categories in rule order first, then any unmatched categories chronologically
    present_groups = list(dict.fromkeys(new_df['group'].tolist()))
    grp_min = new_df.groupby('group')['mtime'].min().to_dict()
    matched_cats = sorted([g for g in present_groups if g in rule_order_map], key=lambda g: rule_order_map[g])
    unmatched_cats = sorted([g for g in present_groups if g not in rule_order_map], key=lambda g: (grp_min[g], g))
    ordered_groups = matched_cats + unmatched_cats
    return new_df, new_recs, ordered_groups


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
