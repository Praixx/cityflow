from pathlib import Path
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds, intersection
from shapely.geometry import box


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def check_spatial_containment(dem_path: Path, osm_path: Path) -> None:
    print("\n=== QA 1: SPATIAL CONTAINMENT CHECK ===")
    gdf = gpd.read_file(osm_path)
    if gdf.crs is None:
        raise ValueError(f"{osm_path.name} has no CRS defined.")

    with rasterio.open(dem_path) as src:
        if src.crs is None:
            raise ValueError(f"{dem_path.name} has no CRS defined.")

        target_crs = src.crs  # EPSG:26917
        gdf_proj = gdf.to_crs(target_crs)
        minx, miny, maxx, maxy = gdf_proj.total_bounds

        dem_box = box(*src.bounds)
        osm_box = box(minx, miny, maxx, maxy)
        inside_raster_bounds = dem_box.contains(osm_box)

        print(f"OSM projected bounds ({target_crs}): ({minx:.2f}, {miny:.2f}, {maxx:.2f}, {maxy:.2f})")
        print(f"DEM bounds           ({target_crs}): {src.bounds}")
        print(f"Strictly inside DEM raster extent: {inside_raster_bounds}")

        # Check valid (non-NoData, finite) coverage across the OSM bounding window
        req_window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        full_window = rasterio.windows.Window(0, 0, src.width, src.height)
        clipped_window = intersection(req_window, full_window).round_offsets().round_lengths()

        nodata = src.nodatavals[0] if src.nodatavals else None
        arr = src.read(1, window=clipped_window).astype(np.float64, copy=False)
        valid_mask = np.isfinite(arr)
        if nodata is not None and np.isfinite(nodata):
            valid_mask &= arr != nodata

        valid_pct = 100.0 * float(valid_mask.mean()) if arr.size else 0.0
        print(f"Valid elevation coverage inside OSM bbox: {valid_pct:.2f}% ({valid_mask.sum():,} / {arr.size:,} px)")

        # Specifically audit the northernmost 50 m strip of the corridor
        north_strip_ymin = maxy - 50.0
        n_req = from_bounds(minx, north_strip_ymin, maxx, maxy, transform=src.transform)
        try:
            n_win = intersection(n_req, full_window).round_offsets().round_lengths()
        except rasterio.errors.WindowError:
            n_win = None

        if n_win is None or n_win.width <= 0 or n_win.height <= 0:
            overhang_m = max(0.0, maxy - src.bounds.top)
            print(
                f"[WARN] Northern 50 m strip has no DEM overlap "
                f"(OSM north exceeds DEM top by {overhang_m:.2f} m)."
            )
        else:
            n_arr = src.read(1, window=n_win).astype(np.float64, copy=False)
            n_valid = np.isfinite(n_arr)
            if nodata is not None and np.isfinite(nodata):
                n_valid &= n_arr != nodata
            n_pct = 100.0 * float(n_valid.mean()) if n_arr.size else 0.0
            print(f"Valid elevation coverage in northern 50 m strip: {n_pct:.2f}%")


def parse_noaa_pds_csv(csv_path: Path) -> pd.DataFrame:
    from io import StringIO
    import csv

    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()

    header_idx = None
    for idx, line in enumerate(lines):
        row = [c.strip().lower() for c in next(csv.reader([line]))] if line.strip() else []
        # Match NOAA Atlas 14 ARI header rows (e.g., contains '100' and at least two other ARI columns)
        ari_hits = sum(token in {"1", "2", "5", "10", "25", "50", "100", "200", "500", "1000"} for token in row)
        if ari_hits >= 3 or any("by duration" in c for c in row):
            header_idx = idx
            break

    if header_idx is None:
        preview = "\n".join(f"  L{i+1}: {l[:120]}" for i, l in enumerate(lines[:25]))
        raise ValueError(f"Could not locate PDS header row in {csv_path.name}.\nFirst 25 lines:\n{preview}")

    table_lines = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            break
        # Stop if a second NOAA table section (e.g., upper/lower CI tables) begins
        if re.match(r'^\s*"?(pds-based|upper|lower|supplementary)', line, flags=re.IGNORECASE):
            break
        table_lines.append(line)

    # Normalize uneven column counts across NOAA rows before reading into pandas
    parsed_rows = list(csv.reader(table_lines))
    max_cols = max(len(r) for r in parsed_rows)
    header = [c.strip() if c.strip() else f"col_{i}" for i, c in enumerate(parsed_rows[0])]
    if len(header) < max_cols:
        header.extend([f"col_{i}" for i in range(len(header), max_cols)])

    normalized = []
    for r in parsed_rows[1:]:
        padded = r + [""] * (max_cols - len(r))
        normalized.append(padded[:max_cols])

    df = pd.DataFrame(normalized, columns=header)
    dur_col = df.columns[0]
    df[dur_col] = df[dur_col].astype(str).str.strip().str.rstrip(":")
    df = df.set_index(dur_col)
    return df

def check_rainfall_parser(rain_path: Path) -> None:
    print("\n=== QA 2: RAINFALL PARSER & BENCHMARK CHECK ===")
    df = parse_noaa_pds_csv(rain_path)
    print(f"Parsed table shape: {df.shape}")
    print(f"Return-period columns: {list(df.columns)}")

    # Locate 60-min row and 100-yr column (handles minor formatting differences)
    row_matches = [r for r in df.index if re.fullmatch(r"60-?min", str(r), flags=re.IGNORECASE)]
    if not row_matches:
        raise KeyError(f"60-min row not found. Sample rows: {list(df.index[:12])}")
    row_key = row_matches[0]
    row_pos = list(df.index).index(row_key)

    col_matches = [c for c in df.columns if re.fullmatch(r"100(-?yr)?", str(c), flags=re.IGNORECASE)]
    if not col_matches:
        raise KeyError(f"100-year column not found in {list(df.columns)}")
    col_key = col_matches[0]

    raw_val = str(df.loc[row_key, col_key]).strip()
    depth_in = float(raw_val)
    print(f"60-min / 100-yr PDS depth: {depth_in:.2f} in")

    # NOAA CSVs often put the 90% CI string in the row immediately beneath the point estimate
    ci_text = None
    if row_pos + 1 < len(df.index):
        next_idx = str(df.index[row_pos + 1])
        if "confidence" in next_idx.lower() or next_idx.startswith("("):
            ci_text = str(df.loc[df.index[row_pos + 1], col_key]).strip()
            print(f"90% CI raw cell:         {ci_text}")

    expected_depth = 5.21
    assert np.isclose(depth_in, expected_depth, atol=1e-2), (
        f"Mismatch: parsed {depth_in}, expected {expected_depth}"
    )
    if ci_text:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ci_text)]
        if len(nums) >= 2:
            low, high = nums[0], nums[1]
            assert np.isclose(low, 3.87, atol=1e-2) and np.isclose(high, 6.93, atol=1e-2), (
                f"CI mismatch: parsed ({low}, {high}), expected (3.87, 6.93)"
            )
    print("[PASS] 60-min / 100-yr value matches NOAA benchmark.")


def main() -> None:
    root = get_project_root()
    dem_path = root / "data" / "raw" / "dem" / "USGS_1M_17_x58y285_FL_MiamiDade_D23.tif"
    osm_path = root / "data" / "raw" / "osm" / "buildings.geojson"
    rain_path = root / "data" / "raw" / "rainfall" / "All_Depth_English_PDS.csv"

    check_spatial_containment(dem_path, osm_path)
    check_rainfall_parser(rain_path)


if __name__ == "__main__":
    main()