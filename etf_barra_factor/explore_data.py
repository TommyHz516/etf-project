"""
Run this ON THE SERVER to explore CacheReader data structure.
Usage: python explore_data.py
"""
import numpy as np
import os
import sys

directory_etf = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'

# ── Import CacheReader (adjust import path if needed) ─────────────────────────
try:
    from datacache import CacheReader
except ImportError:
    try:
        sys.path.insert(0, '/dfs/dataset/31-1772692466690/data/data_etf')
        from datacache import CacheReader
    except ImportError:
        # Try to find it
        import subprocess
        result = subprocess.run(['find', '/dfs', '-name', 'cachereader*', '-o',
                                 '-name', 'CacheReader*', '-o', '-name', 'datacache*'],
                                capture_output=True, text=True)
        print("CacheReader search:\n", result.stdout[:2000])
        raise

r = CacheReader(directory_etf)

# ── 1. List all available tables ──────────────────────────────────────────────
print("=" * 60)
print("Available tables in commoncache:")
tables = sorted(os.listdir(directory_etf))
for t in tables:
    print(f"  {t}")

# ── 2. For key tables, list available sub-fields ──────────────────────────────
KEY_TABLES = [
    'BaseData', 'Returns', 'Shares', 'Limits',
    'BSDU', 'BSPV', 'ActDU', 'ActPV', 'ABMFltv', 'ActMFltv',
    'ABDU', 'ABPV', 'BSMFltv',
    'ETFT0', 'ETFT1', 'ETFNST', 'ETFTOP',
    'Interval5mTickStats', 'Interval5mVolLine',
    'Interval5mCulVol', 'Interval5mOrderLine',
    '__universe', 'CAX', 'StState', 'ListDate',
]

DATE_START = 20240101
DATE_END   = 20240103   # just 2 days to peek

print("\n" + "=" * 60)
print("Sub-fields per table (peeking 2 days):")

for table in KEY_TABLES:
    table_dir = os.path.join(directory_etf, table)
    if not os.path.isdir(table_dir):
        print(f"\n[MISSING] {table}")
        continue

    # List files inside to infer sub-fields
    files = os.listdir(table_dir)
    # Sub-fields may be in subdirs or files named like "field_name"
    print(f"\n[{table}]  ({len(files)} entries)")
    for f in sorted(files)[:20]:
        print(f"    {f}")

    # Try to read a sample
    try:
        data = r.get_raw_data(f'{table}', DATE_START, DATE_END)
        print(f"  -> get_raw_data('{table}'): len={len(data)}, "
              f"type={type(data[0])}, shape={np.array(data[0]).shape}")
        arr = np.array(data[0])
        valid = arr[~np.isnan(arr)] if arr.dtype.kind == 'f' else arr
        print(f"     sample[0][:5] = {arr[:5]}")
    except Exception as e:
        print(f"  -> direct read failed: {e}")
        # Try with a sub-field
        for f in sorted(files)[:3]:
            field = f'{table}.{f}' if '.' not in f else f
            try:
                data = r.get_raw_data(field, DATE_START, DATE_END)
                arr = np.array(data[0])
                print(f"  -> '{field}': shape={arr.shape}, sample={arr[:3]}")
                break
            except Exception as e2:
                pass

# ── 3. Inspect BaseData fields explicitly ────────────────────────────────────
print("\n" + "=" * 60)
print("BaseData field names (trying common names):")

BASEDATA_CANDIDATES = [
    'open', 'high', 'low', 'close', 'volume', 'amount',
    'Open', 'High', 'Low', 'Close', 'Volume', 'Amount',
    'OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME', 'AMOUNT',
    'ret', 'return', 'pct_chg', 'chg',
    'nav', 'NAV', 'Nav',
    'turnover', 'Turnover', 'total_mv', 'circ_mv',
]

for field in BASEDATA_CANDIDATES:
    full = f'BaseData.{field}'
    try:
        data = r.get_raw_data(full, DATE_START, DATE_END)
        arr = np.array(data[0])
        non_nan = np.sum(~np.isnan(arr)) if arr.dtype.kind == 'f' else len(arr)
        print(f"  [OK] '{full}': shape={arr.shape}, non-nan={non_nan}, "
              f"sample={arr[~np.isnan(arr)][:3] if arr.dtype.kind == 'f' else arr[:3]}")
    except Exception:
        pass

# ── 4. Check universe and code mapping ───────────────────────────────────────
print("\n" + "=" * 60)
print("Universe / code mapping:")

universe_candidates = ['__universe', 'universe', 'Universe']
for uc in universe_candidates:
    try:
        uni = r.get_raw_data(uc, DATE_START, DATE_END)
        print(f"  '{uc}': len={len(uni)}, type={type(uni[0])}")
        print(f"  sample: {uni[0][:10]}")
        break
    except Exception as e:
        print(f"  '{uc}': {e}")

# Try getting code list via a different method
try:
    codes = r.get_codes()
    print(f"  r.get_codes(): {codes[:10]}")
except Exception as e:
    print(f"  r.get_codes(): {e}")

try:
    codes = r.codes
    print(f"  r.codes: {codes[:10]}")
except Exception as e:
    print(f"  r.codes: {e}")

try:
    dates = r.get_dates()
    print(f"  r.get_dates()[:5]: {dates[:5]}")
except Exception as e:
    print(f"  r.get_dates(): {e}")

try:
    dates = r.dates
    print(f"  r.dates[:5]: {dates[:5]}")
except Exception as e:
    print(f"  r.dates: {e}")

# ── 5. Inspect Returns table ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Returns / cap / shares fields:")
for field in ['cap', 'ret', 'return', 'Returns', 'Shares', 'shares',
              'close', 'Close', 'volume', 'turnover']:
    try:
        data = r.get_raw_data(field, DATE_START, DATE_END)
        arr = np.array(data[0])
        non_nan = int(np.sum(~np.isnan(arr))) if arr.dtype.kind == 'f' else len(arr)
        print(f"  [OK] '{field}': shape={arr.shape}, non-nan={non_nan}")
    except Exception:
        pass

# ── 6. Check ETFT0 / ETFT1 sub-fields ────────────────────────────────────────
print("\n" + "=" * 60)
print("ETFT0 / ETFT1 sub-fields:")
for table in ['ETFT0', 'ETFT1', 'ETFNST']:
    table_dir = os.path.join(directory_etf, table)
    if os.path.isdir(table_dir):
        files = sorted(os.listdir(table_dir))
        print(f"\n  {table}: {files}")
        for f in files[:5]:
            field = f'{table}.{f}'
            try:
                data = r.get_raw_data(field, DATE_START, DATE_END)
                arr = np.array(data[0])
                print(f"    [OK] '{field}': {arr[:3]}")
            except Exception as e:
                print(f"    [FAIL] '{field}': {e}")

print("\n\nDone exploring.")
