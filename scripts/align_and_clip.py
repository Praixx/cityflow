from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import csv
import re

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box, mapping


CORRIDOR_WGS84 = (25.7615, -80.1935, 25.7645, -80.1895)  # (ymin, xmin, ymax, xmax)
TARGET_CRS = "EPSG:26917"
BUFFER_METERS = 75.0
NODATA_OUT = -999999.0


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_noaa_pds_csv(csv_path: Path) -> pd.DataFrame:
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()

    header_idx = None
    for idx, line in enumerate(lines):
        row = [c.strip().lower() for c in next(csv.reader([line]))] if line.strip() else []
        ari_hits = sum(
            token in {"1", "2", "5", "10", "25", "50", "100", "200", "500", "1000"}
            for token in row
        )
        if ari_hits >= 3 or any("by duration" in c for c in row):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(f"Could not locate PDS header row in {csv_path.name}")

    table_lines = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            break
        if re.match(r'^\s*"?(pds-based|upper|lower|supplementary)', line, flags=re.IGNORECASE):
            break
        table_lines.append(line)

    parsed_rows = list(csv.reader(table_lines))
    max_cols = max(len(r) for r in parsed_rows)
    header = [c.strip() if c.strip() else f"col_{i}" for i, c in enumerate(parsed_rows[0])]
    if len(header) < max_cols:
        header.extend([f"col_{i}" for i in range(len(header), max_cols)])

    normalized = [r + [""] * (max_cols - len(r)) for r in parsed_rows[1:]]
    normalized = [r[:max_cols] for r in normalized]

    df = pd.DataFrame(normalized, columns=header)
    dur_col = df.columns[0]
    df[dur_col] = df[dur_col].astype(str).str.strip().str.rstrip(":")
    return df.set_index(dur_col)


def build_corridor_gdf(buffer_m: float) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    ymin, xmin, ymax, xmax = CORRIDOR_WGS84
    corridor_wgs84 = gpd.GeoDataFrame(
        {"name": ["brickell_corridor"]},
        geometry=[box(xmin, ymin, xmax, ymax)],
        crs="EPSG:4326",
    )
    corridor_proj = corridor_wgs84.to_crs(TARGET_CRS)
    buffered_proj = corridor_proj.copy()
    buffered_proj["geometry"] = corridor_proj.geometry.buffer(buffer_m)
    return corridor_proj, buffered_proj


def harmonize_osm(osm_path: Path, clip_gdf: gpd.GeoDataFrame, gpkg_out: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    gdf = gpd.read_file(osm_path)
    if gdf.crs is None:
        raise ValueError(f"{osm_path.name} has no CRS.")

    gdf_proj = gdf.to_crs(TARGET_CRS)
    gdf_proj = gdf_proj[gdf_proj.geometry.notna() & ~gdf_proj.geometry.is_empty].copy()
    invalid_mask = ~gdf_proj.geometry.is_valid
    if invalid_mask.any():
        gdf_proj.loc[invalid_mask, "geometry"] = gdf_proj.loc[invalid_mask, "geometry"].buffer(0)

    clip_geom = clip_gdf.geometry.union_all()
    clipped = gpd.clip(gdf_proj, clip_geom)

    buildings = clipped[clipped["building"].notna()].copy() if "building" in clipped.columns else clipped.iloc[0:0].copy()
    highways = clipped[clipped["highway"].notna()].copy() if "highway" in clipped.columns else clipped.iloc[0:0].copy()

    if gpkg_out.exists():
        gpkg_out.unlink()

    clip_gdf.to_file(gpkg_out, layer="corridor_buffer_26917", driver="GPKG")
    buildings.to_file(gpkg_out, layer="buildings_26917", driver="GPKG")
    highways.to_file(gpkg_out, layer="highways_26917", driver="GPKG")

    return buildings, highways


def clip_dem(dem_path: Path, clip_gdf: gpd.GeoDataFrame, dem_out: Path) -> dict:
    with rasterio.open(dem_path) as src:
        if str(src.crs) != TARGET_CRS:
            raise ValueError(f"Expected DEM CRS {TARGET_CRS}, got {src.crs}")

        dem_bounds_geom = box(*src.bounds)
        clip_union = clip_gdf.geometry.union_all()
        effective_clip = clip_union.intersection(dem_bounds_geom)
        overhang_dropped = not clip_union.within(dem_bounds_geom)

        out_arr, out_transform = mask(
            src,
            [mapping(effective_clip)],
            crop=True,
            nodata=NODATA_OUT,
            filled=True,
        )

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=NODATA_OUT,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            height=out_arr.shape[1],
            width=out_arr.shape[2],
            transform=out_transform,
        )

        with rasterio.open(dem_out, "w", **profile) as dst:
            dst.write(out_arr.astype(np.float32))

        band = out_arr[0].astype(np.float64)
        valid = np.isfinite(band) & (band != NODATA_OUT)
        return {
            "source_file": dem_path.name,
            "crs": TARGET_CRS,
            "shape_hw": [int(out_arr.shape[1]), int(out_arr.shape[2])],
            "pixel_size_m": [float(src.res[0]), float(src.res[1])],
            "nodata": NODATA_OUT,
            "overhang_trimmed_to_dem_bounds": bool(overhang_dropped),
            "valid_pixels": int(valid.sum()),
            "total_pixels": int(band.size),
            "valid_pct": round(100.0 * float(valid.mean()), 2) if band.size else 0.0,
            "elev_min_m": float(band[valid].min()) if valid.any() else None,
            "elev_max_m": float(band[valid].max()) if valid.any() else None,
            "elev_mean_m": float(band[valid].mean()) if valid.any() else None,
        }


def save_overlay_qa(
    dem_out: Path,
    corridor_proj: gpd.GeoDataFrame,
    clip_gdf: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    highways: gpd.GeoDataFrame,
    plot_out: Path,
) -> None:
    with rasterio.open(dem_out) as src:
        arr = src.read(1).astype(np.float64)
        valid = np.isfinite(arr) & (arr != NODATA_OUT)
        masked = np.ma.masked_where(~valid, arr)
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    im = ax.imshow(masked, extent=extent, origin="upper", cmap="terrain")
    plt.colorbar(im, ax=ax, label="Elevation (m, EPSG:26917)")

    if not highways.empty:
        highways.plot(ax=ax, color="#1f2937", linewidth=0.9, label="Highways")
    if not buildings.empty:
        buildings.plot(ax=ax, facecolor="#dc2626", edgecolor="#7f1d1d", alpha=0.55, linewidth=0.6, label="Buildings")
    clip_gdf.boundary.plot(ax=ax, edgecolor="#f59e0b", linestyle="--", linewidth=1.2, label=f"Buffer ({BUFFER_METERS:.0f} m)")
    corridor_proj.boundary.plot(ax=ax, edgecolor="#ffffff", linewidth=1.5, label="Corridor bbox")

    ax.set_title("Phase 0.2 QA: Harmonized DEM & OSM Alignment (EPSG:26917)")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_out)
    plt.close(fig)


def main() -> None:
    root = get_project_root()
    raw_dem = root / "data" / "raw" / "dem" / "USGS_1M_17_x58y285_FL_MiamiDade_D23.tif"
    raw_osm = root / "data" / "raw" / "osm" / "buildings.geojson"
    raw_rain = root / "data" / "raw" / "rainfall" / "All_Depth_English_PDS.csv"

    processed_dir = root / "data" / "processed"
    output_dir = root / "output"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    gpkg_out = processed_dir / "brickell_osm_26917.gpkg"
    dem_out = processed_dir / "brickell_dem_26917_clipped.tif"
    rain_json_out = processed_dir / "noaa_atlas14_pds_summary.json"
    plot_out = output_dir / "qa_alignment_overlay.png"

    corridor_proj, clip_gdf = build_corridor_gdf(BUFFER_METERS)
    buildings, highways = harmonize_osm(raw_osm, clip_gdf, gpkg_out)
    dem_stats = clip_dem(raw_dem, clip_gdf, dem_out)
    save_overlay_qa(dem_out, corridor_proj, clip_gdf, buildings, highways, plot_out)

    pds_df = parse_noaa_pds_csv(raw_rain)
    row_key = next(r for r in pds_df.index if re.fullmatch(r"60-?min", str(r), flags=re.IGNORECASE))
    depth_60m_100yr = float(pds_df.loc[row_key, "100"])

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target_crs": TARGET_CRS,
        "corridor_wgs84_ymin_xmin_ymax_xmax": list(CORRIDOR_WGS84),
        "buffer_meters": BUFFER_METERS,
        "osm_counts": {
            "buildings_clipped": int(len(buildings)),
            "highways_clipped": int(len(highways)),
        },
        "dem": dem_stats,
        "rainfall_benchmark": {
            "source_file": raw_rain.name,
            "duration": row_key,
            "ari_years": 100,
            "depth_inches": depth_60m_100yr,
        },
        "artifacts": {
            "gpkg": str(gpkg_out.relative_to(root)),
            "dem_tif": str(dem_out.relative_to(root)),
            "overlay_qa_png": str(plot_out.relative_to(root)),
        },
    }
    rain_json_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== PHASE 0.2 COMPLETE ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()