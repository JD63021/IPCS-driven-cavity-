# 3D Lid-Driven Cavity — MATLAB (IPCS–CN, Qp/Q(p-1))

`driver_3d.m` is a high-order FEM solver for the 3D lid-driven cavity.
It uses **Taylor–Hood Qp/Q(p-1)** on affine hexahedra, **IMEX IPCS–CN** time stepping (CN on diffusion, AB2 on convection), a **matrix-free pressure Schur apply** with optional **ICHOL/Jacobi** preconditioning, and writes **ParaView-ready VTU** snapshots plus a **PVD** time index. The mesh nodes can be **tanh-clustered** to refine near walls/corners.

---

## Files you must have together (same folder or on MATLAB path)

> Make sure these are present before you press Run.

```
driver_3d.m                          # main solver (your file)

# VTU/PVD output helpers (called by driver_3d.m)
write_vtu_now.m
write_vtu_hex_vector.m
write_pvd.m

# Convection MEX (called by driver_3d.m for AB2 advection)
advect_matvec_qp_mex.mex*            # a compiled MEX for your OS/CPU
# OR the source, if you plan to compile it:
advect_matvec_qp_mex.cpp
```

**Notes**

* Put all of the above in one directory (or add subfolders to MATLAB path).
* The MEX file name ends with a platform suffix (e.g., `.mexw64`, `.mexa64`, `.mexmaci64`).
* If you **do not** have the MEX yet, see “Running without the MEX (quick fallback)” below.

---

## How to run

1. Install **MATLAB**.
2. Open `driver_3d.m` and click **Run** (or in the Command Window: `driver_3d`).
3. To visualize results, install **ParaView**, then open the generated **`.pvd`** file.

That’s it.

---

## What the code does (quick map)

* **Spaces:** Velocity = Qp per component, Pressure = Q(p-1).
* **Mesh:** Structured per-element nodal grids, optionally **tanh-clustered** (`beta`).
* **Operators:** Sum-factorized 1D blocks (mass, stiffness, grad/div) assembled sparsely.
* **Time stepping:**

  * **Predictor:** PCG on three SPD systems (one per velocity component).
  * **Schur/Poisson:** Matrix-free apply ( S=\sum B^T M^{-1} B ) with ICHOL/Jacobi.
  * **Projection & pressure update:** Standard or **rotational** pressure correction.
* **Output:** VTU snapshots at selected steps + one PVD time index.

---

## Outputs

Files are written in the working directory with a case-specific prefix, e.g.:

```
cavity3d_Q4_N3x3x3_0001.vtu
...
cavity3d_Q4_N3x3x3_0200.vtu
cavity3d_Q4_N3x3x3.pvd
```

Open the **`.pvd`** in ParaView to get the full time series (play, slice, streamlines, etc.).

---

## Parameters you’ll likely touch (at the top of `driver_3d.m`)

* `Nx, Ny, Nz` — elements per direction (e.g., `3,3,3` up to `12,12,12` or more)
* `p` — velocity degree (≥2); pressure is `p-1`
* `Re` — Reynolds number (`mu = 1/Re`), `lidU` — lid speed at `y=1`
* `beta` — tanh clustering strength (`0` = uniform; `~1.5–3` refines near walls/corners)
* `CFL, dt_cap, dt_init, dt_grow, theta` — time-step controls (CN blend `theta = 0.5` recommended)
* `phiPrec` — Schur preconditioner: `'ichol' | 'diag' | 'none'`
* `nSnaps` — number of VTU snapshots

---

## Running without the MEX (quick fallback)

If `advect_matvec_qp_mex` is not available yet, you can still **smoke-test the pipeline** (diffusion-only/Stokes-like behavior) so VTUs/PVD are produced:

Inside the “**Explicit advection (AB2)**” block of `driver_3d.m`, replace the MEX call and AB2 lines with:

```matlab
% Fallback: no convection, so set residuals to zero
Radv_x = zeros(Nv,1); Radv_y = zeros(Nv,1); Radv_z = zeros(Nv,1);
```

This runs end-to-end (snapshots & PVD), but it is **not** the full Navier–Stokes physics until you restore the MEX advection.

When ready, either place a compiled `advect_matvec_qp_mex.mex*` next to `driver_3d.m` **or** compile from the provided `advect_matvec_qp_mex.cpp` in MATLAB (Command Window):

```matlab
mex -O advect_matvec_qp_mex.cpp
```

---

## Minimal troubleshooting

* **“Undefined function `advect_matvec_qp_mex`”**
  → Use the **fallback** above, or compile the MEX from `advect_matvec_qp_mex.cpp`.

* **ICHOL preconditioner fails**
  → The code auto-falls back to Jacobi. You can also change `phiPrec = 'diag'` or relax `ichol_drop`.

* **Divergence too high / PCG iterations large**
  → Lower `CFL` / `dt_cap`, keep `rotational = true`, try `'diag'` then `'ichol'`, or increase `beta` moderately.

---

## License

**MIT License**

```
MIT License

Copyright (c) 2025 Jaydeep Deshpande

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the “Software”), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

---


Put the listed files together, open `driver_3d.m` in MATLAB, press **Run**.
Open the generated **`.pvd`** in **ParaView** to view the time series. If the advection MEX isn’t ready, use the one-line fallback to set `Radv_* = 0` so the pipeline still runs and writes VTUs.
