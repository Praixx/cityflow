from pathlib import Path
import json
import geopandas as gpd
import pandas as pd
import rasterio
from shapely.validation import explain_validity
from pyproj import CRS as PyProjCRS
import numpy as np


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

def audit_dem(dem_dir: Path) -> None:
    print("\n Auditing DEM files")
    tif_files = sorted(dem_dir.glob("*.tif")) + sorted(dem_dir.glob("*.tiff"))
    if not tif_files:
        print("No GeoTIFF files found")
        return

    for tif_path in tif_files:
        print(f"\nFile: {tif_path.name}")
        with rasterio.open(tif_path) as src:
            axis_units = (
            [ax.unit_name for ax in PyProjCRS.from_user_input(src.crs).axis_info]
            if src.crs
            else None
)
            print(f"  Driver:      {src.driver}")
            print(f"  CRS:         {src.crs}")
            print(f"  Axis Units:  {axis_units}")    
            print(f"  Shape (H,W): {src.height} x {src.width} (Bands: {src.count})")
            print(f"  Pixel Size:  dx={src.res[0]}, dy={src.res[1]}")
            print(f"  Bounds:      {src.bounds}")
            print(f"  Dtype:       {src.dtypes}")
            print(f"  NoData:      {src.nodatavals}")

            #read first band to inspect valid elevation statistics
            arr = src.read(1).astype(np.float64, copy=False)
            nodata = src.nodatavals[0] if src.nodatavals else None

            mask = np.isfinite(arr)
            if nodata is not None and np.isfinite(nodata):
                mask &= arr != nodata

            valid = arr[mask]
            if valid.size > 0:
                print(
                    f"  Valid Elev:  min={valid.min():.4f}, max={valid.max():.4f}, "
                    f"mean={valid.mean():.4f}, valid_pixels={valid.size:,} / {arr.size:,}"
                )
            else:
                print("  [WARN] No valid pixels found in band 1.")

            #Check vertical CRS details to see if present in wkt
            wkt = src.crs.to_wkt() if src.crs else ""
            if "VERTCRS" in wkt or "VDatum" in wkt or "NAVD88" in wkt:
                print("Vertical info detected in CRS WKT.")
            tags = src.tags()
            if tags:
                print(f" Metadata tags Sample: {list(tags.keys())[:8]}")


def audit_osm(osm_dir: Path) -> None:
    print("\nAuditing OSM files")
    geojson_files = sorted(osm_dir.glob("*.geojson")) + sorted(osm_dir.glob("*.json"))
    if not geojson_files:
        print("No GeoJSON file found")
        return

    for gj_path in geojson_files:
        print(f"\nFile: {gj_path.name}")
        try:
            gdf = gpd.read_file(gj_path)
        except Exception as exc:
            print(f"  [SKIP] Not a valid GeoJSON vector file ({exc})")
            continue

        print(f"  CRS:            {gdf.crs}")
        print(f"  Total features: {len(gdf):,}")
        print(f"  Bounds:         {tuple(round(x, 6) for x in gdf.total_bounds)}")
        print("  Geometry types:")
        print(gdf.geom_type.value_counts(dropna=False).to_string())

        # Check empty or invalid geometries (indented inside the loop!)
        empty_count = int(gdf.geometry.is_empty.sum())
        invalid_mask = ~gdf.geometry.is_valid
        invalid_count = int(invalid_mask.sum())
        print(f"  Empty geometry:   {empty_count}")
        print(f"  Invalid geometry: {invalid_count}")
        if invalid_count > 0:
            sample_idx = gdf[invalid_mask].index[:3]
            for idx in sample_idx:
                print(f"    Invalid idx {idx}: {explain_validity(gdf.loc[idx, 'geometry'])}")

        # Check key attributes for flood corridor modelling (indented inside the loop!)
        for col in ["building", "highway", "height", "building:levels", "name", "surface"]:
            if col in gdf.columns:
                non_null = int(gdf[col].notna().sum())
                print(f"  Attr '{col}': non-null={non_null:,} / {len(gdf):,}")
            else:
                print(f"  Attr '{col}': [Column not present]")


def audit_rainfall(rain_dir: Path) -> None:
    print("Auditing rainfall data")
    csv_files = sorted(rain_dir.glob("*.csv"))
    if not csv_files:
        print(" no csv file found")
        return
    
    for csv_path in csv_files:
        print(f"\nFile: {csv_path.name}")
        raw_text = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"  Line count: {len(raw_text)}")
        for i, line in enumerate(raw_text[:8]):
            print(f"    L{i+1}: {line[:120]}")

    # NOAA Atlas 14 CSVs often include metadata lines before the main table;
        # attempt a standard read first and report structure cleanly.
        try:
            df = pd.read_csv(csv_path)
            print(f"  Parsed shape (default header): {df.shape}")
            print(f"  Columns sample: {list(df.columns[:8])}")
        except Exception as exc:
            print(f"  [NOTE] Default pd.read_csv raised: {exc}")


def main() -> None:
    root = get_project_root()
    print(f"Auditing project raw data under: {root / 'data' / 'raw'}")
    audit_dem(root / "data" / "raw" / "dem")
    audit_osm(root / "data" / "raw" / "osm")
    audit_rainfall(root / "data" / "raw" / "rainfall")
    print("\n-- AUDIT COMPLETE --")


if __name__ == "__main__":
    main()
