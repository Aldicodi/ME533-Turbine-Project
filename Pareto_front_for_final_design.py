import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

CSV_PATH = "design_search_all_points_3.csv"

# Choose any 3 objective columns and whether each should be maximized (True) or minimized (False)
COLS_3D = ["work_MW", "eta_tt", "AN2"]
MAXIMIZE_3D = [True, True, False]
TOP_N = 10

SELECTED_DESIGN_ID = 14486
FINAL_DESIGN_CSV = "final_design.csv"

def pareto_mask(df: pd.DataFrame, cols: list[str], maximize: list[bool]) -> pd.Series:
  vals = df[cols].to_numpy(dtype=float).copy()
  for idx, is_max in enumerate(maximize):
    if is_max:
      vals[:, idx] *= -1.0

  n = len(vals)
  keep = np.ones(n, dtype=bool)
  for i in range(n):
    if not keep[i]:
      continue
    dominates = np.all(vals <= vals[i], axis=1) & np.any(vals < vals[i], axis=1)
    dominates[i] = False
    if np.any(dominates):
      keep[i] = False
  return pd.Series(keep, index=df.index)

def print_top_pareto_candidates(
    pareto_pts: pd.DataFrame,
    cols: list[str],
    maximize: list[bool],
    top_n: int = 5,
    exclude_extrapolated: bool = False,
):
  candidates = pareto_pts.copy()
  if exclude_extrapolated and "rotor_extrapolated" in candidates.columns:
    candidates = candidates[
        candidates["rotor_extrapolated"].astype(str).str.lower() != "true"
    ]

  if candidates.empty:
    print("No Pareto candidates available to rank.")
    return

  norm_scores = []
  for col, is_max in zip(cols, maximize):
    s = candidates[col].astype(float)
    span = s.max() - s.min()
    if span == 0 or not np.isfinite(span):
      norm_scores.append(pd.Series(1.0, index=candidates.index))
    elif is_max:
      norm_scores.append((s - s.min()) / span)
    else:
      norm_scores.append((s.max() - s) / span)

  candidates["balanced_score"] = sum(norm_scores) / len(norm_scores)

  preferred_cols = [
      "alpha2",
      "beta3",
      "rpm",
      "stator_chord",
      "rotor_chord",
      "work_MW",
      "eta_tt",
      "eta_ts",
      "r_tip_3",
      "AN2",
      "rotor_extrapolated",
      "balanced_score",
  ]
  view_cols = [c for c in preferred_cols if c in candidates.columns]

  print(f"\n=== Top {top_n} Pareto Designs (Balanced Score) ===")
  print(
      candidates.sort_values("balanced_score", ascending=False)[view_cols]
      .head(top_n)
      .to_string(index=True)
  )

#   if "r_tip_3" in candidates.columns:
#     print(f"\n=== Top {top_n} Pareto Designs (Most Compact Designs) ===")
#     print(
#         candidates.sort_values("r_tip_3", ascending=True)[view_cols]
#         .head(top_n)
#         .to_string(index=True)
#     )

# def print_and_save_final_design(
#     csv_path: str, design_id: int, out_csv: str = FINAL_DESIGN_CSV
# ):
#   df = pd.read_csv(csv_path)
#   if design_id not in df.index:
#     raise KeyError(f"Design index {design_id} not found in {csv_path}.")

  # selected_df = df.loc[[design_id]].copy()
  # selected_df.to_csv(out_csv, index=True)

  # row = df.loc[design_id]
  # col_width = max(len(str(col)) for col in df.columns)
  # print(f"\n{'=' * 62}")
  # print(f" FINAL DESIGN #{design_id} ")
  # print(f"{'=' * 62}")
  # for col, val in row.items():
  #   print(f"  {str(col):<{col_width}} : {val}")
  # print(f"{'=' * 62}")
  # print(f"Saved final design to: {out_csv}")

def plot_3d_pareto_surface(
    csv_path: str, cols: list[str], maximize: list[bool], final_design_id: None,
):
  df = pd.read_csv(csv_path)
  ok = df[df["status"].astype(str).str.strip().str.lower() == "ok"].dropna(
      subset=cols
  )

  pareto_pts = ok[pareto_mask(ok, cols, maximize)].copy()
  # Deduplicate duplicate (x, y) coordinates so Delaunay triangulation succeeds cleanly
  surf_pts = pareto_pts.groupby([cols[0], cols[1]], as_index=False)[
      cols[2]
  ].mean()

  fig = plt.figure(figsize=(10, 7))
  ax = fig.add_subplot(111, projection="3d")

  ax.scatter(
      ok[cols[0]], ok[cols[1]], ok[cols[2]],
      c="gray", s=8, alpha=0.3, label="Feasible Designs",
  )
  ax.scatter(
      pareto_pts[cols[0]], pareto_pts[cols[1]], pareto_pts[cols[2]],
      c="red", s=12, label="Pareto points",
  )

  if len(surf_pts) >= 3:
    tri = Delaunay(surf_pts[[cols[0], cols[1]]].to_numpy())
    ax.plot_trisurf(
        surf_pts[cols[0]], surf_pts[cols[1]], surf_pts[cols[2]],
        triangles=tri.simplices, color="red", alpha=0.1
    )

  if final_design_id:
    selected_df = df.loc[[final_design_id]].copy()

    ax.scatter(
          selected_df[cols[0]], selected_df[cols[1]], selected_df[cols[2]],
          c="k", s=50, label="Final Design",
      )

  ax.set_xlabel("Work Extraction [MW]")
  ax.set_ylabel("Total-to-Total Efficiency [-]")
  ax.set_zlabel("Structural Coefficient AN$^2$ [m$^2$rpm$^2$]")
  ax.view_init(elev=22.0, azim=40.0)
  ax.legend()
  plt.tight_layout()
  plt.show()

  return pareto_pts

if __name__ == "__main__":
    pareto_df = plot_3d_pareto_surface(CSV_PATH, COLS_3D, MAXIMIZE_3D, SELECTED_DESIGN_ID)
    print_top_pareto_candidates(
      pareto_df, COLS_3D, MAXIMIZE_3D, top_n=TOP_N, exclude_extrapolated=False
  )
    #print_and_save_final_design(CSV_PATH, SELECTED_DESIGN_ID, FINAL_DESIGN_CSV)