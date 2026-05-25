cat > ~/capstone_project/deformation_analysis.py << 'ENDOFSCRIPT'
#!/usr/bin/env python3
"""
Wall Deformation Analysis v3
- FPFH + RANSAC coarse alignment
- Point-to-Plane ICP fine alignment
- Outlier removal (distances > 20cm are discarded and excluded from analysis)
- Colored PLY output in UTM coordinates
- TRUE VERTICAL transects at 5 GCP locations:
    * Points close to each GCP's XY are selected (XY_RADIUS tolerance)
    * Plot: X = deformation (cm), Y = height Z (UTM m)  ← vertical profile
- Cross-section PNG: 5 vertical profiles stacked vertically
- Wall transection PNG: 5 vertical profiles side-by-side, median trend curve
- Advanced histogram (min, mean, median, 90th%, 95th%, max marked)
- ICP fitness and RMSE included in all visuals and the final report
"""

import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
import os, shutil, time

# ─── SETTINGS ────────────────────────────────────────────────────────────────
REF_PLY    = "/root/capstone_project/10_2025.ply"
NEW_PLY    = "/root/capstone_project/01_04_2026.ply"
OUT_DIR    = "/root/capstone_project/deformation_out"
MAX_DIST   = 0.20    # m – outlier threshold & color scale upper limit (20 cm)
VOXEL      = 0.005   # m – voxel downsample (5 mm)
ICP_THRESH = 0.05
XY_RADIUS  = 0.30    # m – XY radius around GCP for vertical transect (30 cm)
# Transects are now TRUE VERTICAL:
# All points within XY_RADIUS of the GCP's XY point are selected,
# Plot Y-axis = Z (height), X-axis = deformation (cm)

# GCP Coordinates (UTM) for 5 Z values
# The upper GCP is taken from each pair (high Z → top of the wall)
TRANSECT_GCPS = [
    [4543498.7416, 158949.5894, 119.959, "GCP9"],
    [4543500.0757, 158947.7964, 119.862, "GCP14"],
    [4543501.6713, 158945.6626, 119.742, "GCP22"],
    [4543504.2777, 158942.164,  119.745, "GCP32"],
    [4543505.6494, 158940.3548, 119.716, "GCP41"],
]
# ─────────────────────────────────────────────────────────────────────────────

# ── PREPARE DIRECTORY ────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
for item in os.listdir(OUT_DIR):
    p = os.path.join(OUT_DIR, item)
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

log(f"Output directory cleared: {OUT_DIR}")

# ── 1. LOAD ──────────────────────────────────────────────────────────────────
log("Loading PLY files...")
ref = o3d.io.read_point_cloud(REF_PLY)
new = o3d.io.read_point_cloud(NEW_PLY)
log(f"  Reference : {len(ref.points):,} points")
log(f"  New       : {len(new.points):,} points")

# ── 2. VOXEL DOWNSAMPLE ──────────────────────────────────────────────────────
log(f"Voxel downsampling ({VOXEL*1000:.0f} mm)...")
ref_ds = ref.voxel_down_sample(VOXEL)
new_ds = new.voxel_down_sample(VOXEL)
log(f"  Reference ds: {len(ref_ds.points):,} | New ds: {len(new_ds.points):,}")

# ── 3. SAVE UTM CENTER, THEN TRANSLATE TO LOCAL ──────────────────────────────
log("Centering coordinates...")
ref_center = np.asarray(ref_ds.points).mean(axis=0)  # UTM center — saved
ref_ds.translate(-ref_center)
new_ds.translate(-ref_center)
ref.translate(-ref_center)
new.translate(-ref_center)
log(f"  UTM center: {ref_center}")

# Translate GCP coordinates to local system
gcps_local = []
for coord in TRANSECT_GCPS:
    local_pt = np.array(coord[:3]) - ref_center
    gcps_local.append((local_pt, coord[3]))

# ── 4. COMPUTE NORMALS ───────────────────────────────────────────────────────
log("Computing normals...")
for pc in [ref_ds, new_ds]:
    pc.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 5, max_nn=30))
    pc.orient_normals_consistent_tangent_plane(20)

# ── 5. COARSE ALIGNMENT — FPFH + RANSAC ──────────────────────────────────────
log("Coarse alignment (FPFH + RANSAC)...")

def compute_fpfh(pc, vox):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pc, o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 15, max_nn=100))

r_fpfh      = compute_fpfh(ref_ds, VOXEL)
n_fpfh      = compute_fpfh(new_ds, VOXEL)
dist_thresh = VOXEL * 2.5

result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
    new_ds, ref_ds, n_fpfh, r_fpfh,
    mutual_filter=True,
    max_correspondence_distance=dist_thresh,
    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
    ransac_n=4,
    checkers=[
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
    ],
    criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4_000_000, 500),
)
log(f"  RANSAC fitness: {result_ransac.fitness:.4f}  rmse: {result_ransac.inlier_rmse*100:.2f} cm")

# ── 6. FINE ALIGNMENT — ICP ──────────────────────────────────────────────────
log("Fine alignment (Point-to-Plane ICP)...")
result_icp = o3d.pipelines.registration.registration_icp(
    new_ds, ref_ds,
    max_correspondence_distance=ICP_THRESH,
    init=result_ransac.transformation,
    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
)
T = result_icp.transformation
icp_fitness = result_icp.fitness
icp_rmse    = result_icp.inlier_rmse
log(f"  ICP fitness : {icp_fitness:.4f}  rmse: {icp_rmse*100:.3f} cm")

# ── 7. APPLY TRANSFORMATION ──────────────────────────────────────────────────
log("Applying transformation to full cloud...")
new.transform(T)

# ── 8. DISTANCE COMPUTATION + OUTLIER REMOVAL ────────────────────────────────
log("Computing point-to-point distances...")
dist_all   = np.asarray(new.compute_point_cloud_distance(ref))
mask_valid = dist_all <= MAX_DIST
dist_filt  = dist_all[mask_valid]
pts_all    = np.asarray(new.points)
pts_filt   = pts_all[mask_valid]

n_total   = len(dist_all)
n_valid   = mask_valid.sum()
n_outlier = (~mask_valid).sum()

d_min    = dist_filt.min()   * 100
d_mean   = dist_filt.mean()  * 100
d_med    = np.percentile(dist_filt, 50) * 100
d_p90    = np.percentile(dist_filt, 90) * 100
d_p95    = np.percentile(dist_filt, 95) * 100
d_max    = dist_filt.max()   * 100

log(f"  Total points      : {n_total:,}")
log(f"  Valid (<{MAX_DIST*100:.0f}cm)  : {n_valid:,} ({n_valid/n_total*100:.1f}%)")
log(f"  Outliers (>{MAX_DIST*100:.0f}cm): {n_outlier:,} ({n_outlier/n_total*100:.1f}%) — removed")
log(f"  Min: {d_min:.2f} cm  Mean: {d_mean:.2f} cm  Median: {d_med:.2f} cm")
log(f"  90th%: {d_p90:.2f} cm  95th%: {d_p95:.2f} cm  Max: {d_max:.2f} cm")

norm = Normalize(vmin=0, vmax=MAX_DIST)
cmap = matplotlib.colormaps['jet']

# ── 9. COLORED PLY IN UTM COORDINATES ────────────────────────────────────────
log("Generating colored PLY in UTM coordinates...")
# Add ref_center back to local coordinates → convert back to UTM
pts_utm = pts_filt + ref_center   # (N, 3) UTM coordinates

colors      = cmap(norm(dist_filt))[:, :3]
new_colored = o3d.geometry.PointCloud()
new_colored.points = o3d.utility.Vector3dVector(pts_utm)   # ← UTM coordinates
new_colored.colors = o3d.utility.Vector3dVector(colors)

out_ply = os.path.join(OUT_DIR, "deformation_colored.ply")
o3d.io.write_point_cloud(out_ply, new_colored)
log(f"  Colored PLY (in UTM coordinates) saved: {out_ply}")

# ── 10. HISTOGRAM ────────────────────────────────────────────────────────────
log("Generating histogram...")

fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

counts, bins, patches = ax.hist(
    dist_filt * 100, bins=150,
    edgecolor='none', alpha=0.9, zorder=2
)

# Color the bars using jet colormap — bc is cm, norm expects meters → /100
bin_centers = 0.5 * (bins[:-1] + bins[1:])
for patch, bc in zip(patches, bin_centers):
    patch.set_facecolor(cmap(norm(bc / 100)))
    patch.set_alpha(0.88)

# Vertical reference lines
vlines = [
    (d_min,  '#00AACC', '--', f'Min: {d_min:.2f} cm'),
    (d_med,  '#FF9900', '-',  f'Median: {d_med:.2f} cm'),
    (d_mean, '#DD2222', '-',  f'Mean: {d_mean:.2f} cm'),
    (d_p90,  '#8800CC', '--', f'90th%: {d_p90:.2f} cm'),
    (d_p95,  '#CC3300', '--', f'95th%: {d_p95:.2f} cm'),
    (d_max,  '#000000', ':',  f'Max: {d_max:.2f} cm'),
]
for val, color, ls, lbl in vlines:
    ax.axvline(val, color=color, linewidth=1.8, linestyle=ls, label=lbl, zorder=3)

# ICP + point count box — top right
icp_text = (f"ICP Fitness : {icp_fitness:.4f}\n"
            f"ICP RMSE    : {icp_rmse*100:.3f} cm\n"
            f"Valid n    : {n_valid:,}\n"
            f"Outliers    : {n_outlier:,}  (>{MAX_DIST*100:.0f} cm)")
ax.text(0.985, 0.97, icp_text,
        transform=ax.transAxes, fontsize=9,
        verticalalignment='top', horizontalalignment='right',
        color='black',
        bbox=dict(facecolor='#f5f5f5', edgecolor='#cccccc',
                  boxstyle='round,pad=0.5', alpha=0.95),
        zorder=5)

ax.set_xlabel("Deformation Distance (cm)", fontsize=12)
ax.set_ylabel("Point Count", fontsize=12)
ax.set_title(
    f"Deformation Distribution  —  Full Surface\n"
    f"10_2025 → 01_04_2026   (Outliers >{MAX_DIST*100:.0f} cm removed)",
    fontsize=13, pad=10
)
ax.set_xlim(0, MAX_DIST * 100 * 1.05)
ax.tick_params(labelsize=10)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.35, color='grey', zorder=1)
ax.legend(fontsize=9, loc='upper right',
          bbox_to_anchor=(0.985, 0.72),
          framealpha=0.92, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "histogram.png"), dpi=150,
            facecolor='white')
plt.close()
log("  histogram.png saved")

# ── 11. CROSS-SECTION PNG — 5 VERTICAL TRANSECTS stacked horizontally ───────
# Each subplot: X = deformation (cm), Y = height UTM-Z (m)
# Background: light colored scatter; Foreground: clean median profile curve
log(f"Generating cross-section PNG (XY radius: {XY_RADIUS*100:.0f}cm)...")

pts_xy = pts_filt[:, :2]   # local XY

section_stats = []
fig_cs, axes_cs = plt.subplots(1, 5, figsize=(22, 10), sharey=False)
fig_cs.patch.set_facecolor('#0d1117')

for i, (pt_local, label) in enumerate(gcps_local):
    gcp_xy    = pt_local[:2]
    gcp_z_utm = pt_local[2] + ref_center[2]

    xy_dist     = np.linalg.norm(pts_xy - gcp_xy, axis=1)
    mask_slice  = xy_dist <= XY_RADIUS
    slice_pts   = pts_filt[mask_slice]
    slice_dist  = dist_filt[mask_slice]
    slice_z_utm = slice_pts[:, 2] + ref_center[2]

    ax = axes_cs[i]
    ax.set_facecolor('#161b22')
    ax.spines[:].set_color('#30363d')
    ax.tick_params(colors='#adbac7', labelsize=8)

    n_pts = mask_slice.sum()
    log(f"  {label}: {n_pts:,} points  Z: "
        + (f"{slice_z_utm.min():.2f}–{slice_z_utm.max():.2f}m" if n_pts > 0 else "—"))

    if n_pts < 5:
        ax.text(0.5, 0.5,
                f"{label}\nInsufficient points\n(n={n_pts})\nXY_RADIUS can be increased",
                ha='center', va='center', fontsize=10,
                color='#adbac7', transform=ax.transAxes)
        ax.set_title(f"{label}", color='white', fontsize=11)
        continue

    d_cm = slice_dist * 100

    # ── background: light colored scatter ──
    ax.scatter(d_cm, slice_z_utm,
               c=slice_dist, cmap='jet', norm=norm,
               s=3, alpha=0.35, rasterized=True, zorder=2)

    # ── foreground: binned median curve (clean profile line) ──
    n_bins  = min(120, max(15, int(n_pts / 20)))
    z_edges = np.linspace(slice_z_utm.min(), slice_z_utm.max(), n_bins + 1)
    bin_med, bin_p25, bin_p75, bin_cent = [], [], [], []
    for b in range(n_bins):
        bmask = (slice_z_utm >= z_edges[b]) & (slice_z_utm < z_edges[b + 1])
        if bmask.sum() > 2:
            bd = d_cm[bmask]
            bin_med.append(np.median(bd))
            bin_p25.append(np.percentile(bd, 25))
            bin_p75.append(np.percentile(bd, 75))
            bin_cent.append((z_edges[b] + z_edges[b + 1]) / 2)

    if len(bin_cent) > 2:
        bm   = np.array(bin_med)
        bp25 = np.array(bin_p25)
        bp75 = np.array(bin_p75)
        bc   = np.array(bin_cent)
        # IQR band
        ax.fill_betweenx(bc, bp25, bp75,
                         alpha=0.25, color='#FF5722', zorder=3,
                         label='IQR (25–75%)')
        # Median profile line
        ax.plot(bm, bc,
                color='#FF5722', linewidth=2.5, zorder=5,
                label='Median Profile', solid_capstyle='round')

    mean_d = d_cm.mean()
    std_d  = d_cm.std()
    max_d  = d_cm.max()
    p90_d  = np.percentile(d_cm, 90)
    med_d  = np.median(d_cm)

    ax.axvline(mean_d, color='#FFEB3B', lw=1.2, ls='--',
               label=f'Mean {mean_d:.1f}cm', zorder=4)
    ax.axvline(p90_d,  color='#AB47BC', lw=1.0, ls=':',
               label=f'90th% {p90_d:.1f}cm', zorder=4)
    ax.axhline(gcp_z_utm, color='#00E5FF', lw=0.8, ls='--', alpha=0.6,
               label=f'GCP {gcp_z_utm:.2f}m', zorder=4)

    ax.set_xlim(0, MAX_DIST * 100 * 1.05)
    ax.set_xlabel("Deformation (cm)", color='#adbac7', fontsize=9)
    ax.set_ylabel("Height — UTM Z (m)", color='#adbac7', fontsize=9)
    ax.set_title(
        f"{label}\nn={n_pts:,}  mean={mean_d:.1f}  max={max_d:.1f}cm",
        color='white', fontsize=10, pad=5
    )
    ax.grid(True, linestyle='--', alpha=0.15, color='white', zorder=1)
    ax.legend(fontsize=7, facecolor='#21262d', edgecolor='#30363d',
              labelcolor='white', loc='lower right', framealpha=0.85)

    section_stats.append({
        "label":   label,
        "z_utm":   gcp_z_utm,
        "n_nokta": int(n_pts),
        "ort_cm":  mean_d,
        "std_cm":  std_d,
        "maks_cm": max_d,
        "p90_cm":  p90_d,
        "med_cm":  med_d,
    })

# ICP box — info overlay on figure
fig_cs.text(0.5, 0.01,
    f"ICP Fitness: {icp_fitness:.4f}   |   ICP RMSE: {icp_rmse*100:.3f} cm   |   "
    f"Outlier Threshold: >{MAX_DIST*100:.0f}cm removed   |   XY Radius: ±{XY_RADIUS*100:.0f}cm",
    ha='center', fontsize=9, color='#adbac7',
    bbox=dict(facecolor='#21262d', edgecolor='#30363d',
              boxstyle='round,pad=0.4', alpha=0.9))

fig_cs.suptitle(
    "Cross-Section — 5 Vertical Deformation Profiles  ·  10_2025 → 01_04_2026",
    fontsize=13, color='white', y=1.01
)
plt.tight_layout(rect=[0, 0.04, 1, 1])
cs_path = os.path.join(OUT_DIR, "cross_section.png")
plt.savefig(cs_path, dpi=150, bbox_inches='tight',
            facecolor=fig_cs.get_facecolor())
plt.close()
log(f"  cross_section.png saved: {cs_path}")

# ── 12. WALL MAP PNG — FRONT VIEW OF WALL + TRANSECT LINES ──────────────────
log("Generating wall map PNG (2D front view)...")

# Project full filtered cloud onto UTM-X (horizontal) × UTM-Z (vertical) plane
# color = deformation. Overlay 5 vertical transect lines.
pts_x_utm_all = pts_filt[:, 0] + ref_center[0]   # UTM X — horizontal
pts_z_utm_all = pts_filt[:, 2] + ref_center[2]   # UTM Z — vertical (height)

fig_wm, ax_wm = plt.subplots(figsize=(20, 9))
fig_wm.patch.set_facecolor('#0d1117')
ax_wm.set_facecolor('#0d1117')

# ── Point cloud 2D projection ──
sc_wm = ax_wm.scatter(
    pts_x_utm_all, pts_z_utm_all,
    c=dist_filt, cmap='jet', norm=norm,
    s=1, alpha=0.6, rasterized=True, zorder=2
)

# ── 5 GCP transect locations: vertical dashed line + label ──
for pt_local, label in gcps_local:
    gcp_x_utm = pt_local[0] + ref_center[0]
    gcp_z_utm = pt_local[2] + ref_center[2]

    # Vertical line — along the entire height of the wall
    ax_wm.axvline(gcp_x_utm,
                  color='white', linewidth=1.2, linestyle='--',
                  alpha=0.85, zorder=4)
    # GCP Z point indicator marker
    ax_wm.plot(gcp_x_utm, gcp_z_utm,
               marker='D', markersize=7, color='white',
               markeredgecolor='#00E5FF', markeredgewidth=1.5,
               zorder=5)
    # Label
    ax_wm.text(gcp_x_utm, pts_z_utm_all.max() + 0.05,
               label, color='white', fontsize=8,
               ha='center', va='bottom', fontweight='bold',
               bbox=dict(facecolor='#21262d', edgecolor='#30363d',
                         boxstyle='round,pad=0.25', alpha=0.85),
               zorder=6)

# Colorbar
cb_wm = plt.colorbar(sc_wm, ax=ax_wm, orientation='vertical',
                     fraction=0.025, pad=0.01)
cb_wm.set_label('Deformation (m)', color='white', fontsize=10)
cb_wm.set_ticks([0, 0.05, 0.10, 0.15, 0.20])
cb_wm.set_ticklabels(['0 cm', '5 cm', '10 cm', '15 cm', '≥20 cm'])
cb_wm.ax.yaxis.set_tick_params(color='white')
plt.setp(cb_wm.ax.yaxis.get_ticklabels(), color='white')

ax_wm.set_xlabel("UTM X (m)", color='#adbac7', fontsize=11)
ax_wm.set_ylabel("Height — UTM Z (m)", color='#adbac7', fontsize=11)
ax_wm.tick_params(colors='#adbac7', labelsize=9)
ax_wm.spines[:].set_color('#30363d')
ax_wm.grid(True, linestyle='--', alpha=0.12, color='white', zorder=1)
ax_wm.set_aspect('equal', adjustable='box')  # preserve wall proportions

# ICP + statistics box
info = (f"ICP Fitness: {icp_fitness:.4f}   ICP RMSE: {icp_rmse*100:.3f} cm\n"
        f"Mean: {d_mean:.2f}cm   Median: {d_med:.2f}cm   "
        f"90th%: {d_p90:.2f}cm   Max: {d_max:.2f}cm\n"
        f"Valid Points: {n_valid:,}   Outliers Removed: {n_outlier:,} (>{MAX_DIST*100:.0f}cm)")
ax_wm.text(0.01, 0.02, info,
           transform=ax_wm.transAxes, fontsize=8.5,
           color='white', va='bottom',
           bbox=dict(facecolor='#21262d', edgecolor='#30363d',
                     boxstyle='round,pad=0.4', alpha=0.92),
           zorder=7)

ax_wm.set_title(
    "Wall Map — Wall Front View Deformation Map  ·  10_2025 → 01_04_2026\n"
    "Dashed Vertical Lines = GCP Transect Locations",
    color='white', fontsize=12, pad=10
)

plt.tight_layout()
wm_path = os.path.join(OUT_DIR, "wall_map.png")
plt.savefig(wm_path, dpi=150, bbox_inches='tight',
            facecolor=fig_wm.get_facecolor())
plt.close()
log(f"  wall_map.png saved: {wm_path}")

# ── 13. WALL TRANSECTION PNG — 5 VERTICAL TRANSECTS side-by-side ───────────
log("Generating wall transection PNG (5 vertical profiles side-by-side)...")

fig_wt, axes_wt = plt.subplots(1, 5, figsize=(22, 10), sharey=False)
fig_wt.patch.set_facecolor('#0d1117')

sm_wt = cm.ScalarMappable(cmap='jet', norm=norm)
sm_wt.set_array([])

for i, (pt_local, label) in enumerate(gcps_local):
    gcp_xy    = pt_local[:2]
    gcp_z_utm = pt_local[2] + ref_center[2]

    xy_dist    = np.linalg.norm(pts_xy - gcp_xy, axis=1)
    mask_slice = xy_dist <= XY_RADIUS
    slice_pts  = pts_filt[mask_slice]
    slice_dist = dist_filt[mask_slice]
    slice_z_utm = slice_pts[:, 2] + ref_center[2]

    ax = axes_wt[i]
    ax.set_facecolor('#161b22')
    ax.spines[:].set_color('#30363d')
    ax.tick_params(colors='#adbac7', labelsize=8)

    if mask_slice.sum() < 5:
        ax.text(0.5, 0.5,
                f"{label}\nInsufficient points\n(n={mask_slice.sum()})",
                ha='center', va='center', fontsize=11,
                color='white', transform=ax.transAxes)
        ax.set_title(label, color='white', fontsize=11)
        continue

    d_cm = slice_dist * 100

    # VERTICAL TRANSECT: X = deformation (cm), Y = Z height (UTM m)
    sc = ax.scatter(d_cm, slice_z_utm,
                    c=slice_dist, cmap='jet', norm=norm,
                    s=4, alpha=0.7, rasterized=True)

    # Binned median curve — deformation trend along Z
    n_bins    = min(80, max(10, int(mask_slice.sum() / 30)))
    z_edges   = np.linspace(slice_z_utm.min(), slice_z_utm.max(), n_bins + 1)
    bin_med   = []
    bin_cent  = []
    for b in range(n_bins):
        bmask = (slice_z_utm >= z_edges[b]) & (slice_z_utm < z_edges[b + 1])
        if bmask.sum() > 2:
            bin_med.append(np.median(d_cm[bmask]))
            bin_cent.append((z_edges[b] + z_edges[b + 1]) / 2)

    if len(bin_cent) > 2:
        ax.plot(bin_med, bin_cent,
                color='#FF5722', linewidth=2.5, zorder=4,
                label='Z-Median Trend')

    mean_d = d_cm.mean()
    max_d  = d_cm.max()
    med_d  = np.median(d_cm)

    ax.axvline(mean_d, color='#FFEB3B', lw=1.5, ls='--',
               label=f'Mean: {mean_d:.2f}cm', zorder=3)
    ax.axvline(max_d,  color='#FF1744', lw=1.2, ls=':',
               label=f'Max: {max_d:.2f}cm', zorder=3)
    ax.axvline(med_d,  color='#00E5FF', lw=1.2, ls='-.',
               label=f'Med: {med_d:.2f}cm', zorder=3)

    # GCP height horizontal line
    ax.axhline(gcp_z_utm, color='white', lw=0.8, ls='--', alpha=0.5,
               label=f'GCP: {gcp_z_utm:.2f}m')

    ax.set_xlim(0, MAX_DIST * 100 * 1.05)
    ax.set_xlabel("Deformation (cm)", color='#adbac7', fontsize=9)
    ax.set_ylabel("Height — UTM Z (m)", color='#adbac7', fontsize=9)
    ax.set_title(
        f"{label}\nGCP Z={gcp_z_utm:.3f}m\nn={mask_slice.sum():,}",
        color='white', fontsize=10, pad=6
    )
    ax.grid(True, linestyle='--', alpha=0.2, color='white')
    ax.legend(fontsize=7, facecolor='#21262d', edgecolor='#30363d',
              labelcolor='white', loc='lower right')

# Shared colorbar
cbar_ax = fig_wt.add_axes([0.92, 0.15, 0.015, 0.7])
cb = fig_wt.colorbar(sm_wt, cax=cbar_ax)
cb.set_label('Deformation (m)', color='white', fontsize=10)
cb.ax.yaxis.set_tick_params(color='white')
plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')

fig_wt.suptitle(
    f"Wall Transection — Vertical Deformation Profiles  ·  10_2025 → 01_04_2026\n"
    f"ICP Fitness: {icp_fitness:.4f}   ICP RMSE: {icp_rmse*100:.3f} cm   "
    f"X = Deformation(cm) · Y = Height(m) · Orange = Z-Median Trend Line",
    fontsize=12, color='white', y=1.01
)
plt.subplots_adjust(left=0.05, right=0.91, top=0.93, bottom=0.07, wspace=0.12)

wt_path = os.path.join(OUT_DIR, "wall_transection.png")
plt.savefig(wt_path, dpi=150, bbox_inches='tight',
            facecolor=fig_wt.get_facecolor())
plt.close()
log(f"  wall_transection.png saved: {wt_path}")

# ── 13. COLORBAR PNG ─────────────────────────────────────────────────────────
sm = cm.ScalarMappable(cmap='jet', norm=norm)
sm.set_array([])
fig_cb, ax_cb = plt.subplots(figsize=(7, 1.8))
fig_cb.patch.set_facecolor('#0d1117')
ax_cb.set_facecolor('#0d1117')
fig_cb.subplots_adjust(bottom=0.55)
cb2 = fig_cb.colorbar(sm, cax=ax_cb, orientation='horizontal')
cb2.set_label('Deformation Distance (cm)', fontsize=11, color='white')
cb2.set_ticks([0, MAX_DIST/4, MAX_DIST/2, 3*MAX_DIST/4, MAX_DIST])
cb2.set_ticklabels([
    '0 cm', f'{MAX_DIST*25:.0f} cm', f'{MAX_DIST*50:.0f} cm',
    f'{MAX_DIST*75:.0f} cm', f'≥{MAX_DIST*100:.0f} cm'
])
cb2.ax.xaxis.set_tick_params(color='white')
plt.setp(cb2.ax.xaxis.get_ticklabels(), color='white')
ax_cb.set_title('Wall Deformation Measurement  ·  10_2025 → 01_04_2026',
                pad=8, color='white', fontsize=11)
plt.savefig(os.path.join(OUT_DIR, "colorbar.png"), dpi=150,
            bbox_inches='tight', facecolor=fig_cb.get_facecolor())
plt.close()

# ── 14. SUMMARY REPORT ───────────────────────────────────────────────────────
report_path = os.path.join(OUT_DIR, "report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=" * 65 + "\n")
    f.write("WALL DEFORMATION ANALYSIS REPORT v2\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"Date      : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Reference : {REF_PLY}\n")
    f.write(f"New       : {NEW_PLY}\n\n")
    f.write("─" * 65 + "\n")
    f.write("ALIGNMENT\n")
    f.write(f"  RANSAC fitness : {result_ransac.fitness:.4f}\n")
    f.write(f"  RANSAC RMSE    : {result_ransac.inlier_rmse*100:.3f} cm\n")
    f.write(f"  ICP fitness    : {icp_fitness:.4f}\n")
    f.write(f"  ICP RMSE       : {icp_rmse*100:.3f} cm\n\n")
    f.write("─" * 65 + "\n")
    f.write("POINT FILTERING\n")
    f.write(f"  Total points   : {n_total:,}\n")
    f.write(f"  Valid points   : {n_valid:,}  ({n_valid/n_total*100:.1f}%)\n")
    f.write(f"  Outliers rem.  : {n_outlier:,}  ({n_outlier/n_total*100:.1f}%)  [>{MAX_DIST*100:.0f}cm]\n\n")
    f.write("─" * 65 + "\n")
    f.write("GENERAL STATISTICS (outliers removed)\n")
    f.write(f"  Minimum  : {d_min:.2f} cm\n")
    f.write(f"  Mean     : {d_mean:.2f} cm\n")
    f.write(f"  Median   : {d_med:.2f} cm\n")
    f.write(f"  90th%    : {d_p90:.2f} cm\n")
    f.write(f"  95th%    : {d_p95:.2f} cm\n")
    f.write(f"  Maximum  : {d_max:.2f} cm\n\n")
    f.write("─" * 65 + "\n")
    f.write(f"VERTICAL TRANSECT SUMMARY  (5 GCP locations, XY±{XY_RADIUS*100:.0f}cm radius)\n")
    f.write(f"  Plot axes: X = Deformation(cm), Y = Height-UTM Z(m)\n\n")
    hdr = f"  {'Label':<8} {'Z(m)':>9}  {'n':>7}  {'Mean':>7}  {'Std':>7}  {'Med':>7}  {'90th%':>7}  {'Max':>7}\n"
    f.write(hdr)
    f.write("  " + "-" * 60 + "\n")
    for s in section_stats:
        f.write(f"  {s['label']:<8} {s['z_utm']:>9.3f}  "
                f"{s['n_nokta']:>7,}  "
                f"{s['ort_cm']:>6.2f}cm  "
                f"{s['std_cm']:>6.2f}cm  "
                f"{s['med_cm']:>6.2f}cm  "
                f"{s['p90_cm']:>6.2f}cm  "
                f"{s['maks_cm']:>6.2f}cm\n")
    f.write("\n─" * 32 + "\n")
    f.write("OUTPUT FILES\n")
    for fn in ["deformation_colored.ply", "wall_map.png", "cross_section.png",
               "wall_transection.png", "histogram.png",
               "colorbar.png", "report.txt"]:
        f.write(f"  {os.path.join(OUT_DIR, fn)}\n")
    f.write("\n" + "=" * 65 + "\n")
    f.write("ANALYSIS COMPLETE.\n")

log("=" * 55)
log("ANALYSIS COMPLETE!")
log(f"Outputs saved to: {OUT_DIR}")
print()
with open(report_path, encoding="utf-8") as f:
    print(f.read())
ENDOFSCRIPT