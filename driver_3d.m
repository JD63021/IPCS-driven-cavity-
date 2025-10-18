%% IPCS–CN 3D (Qp–Q(p-1), tanh) + VTU/PVD snapshots
% - Velocity: Qp on (Nx*p+1)×(Ny*p+1)×(Nz*p+1)
% - Pressure: Q(p-1) on (Nx*(p-1)+1)×(Ny*(p-1)+1)×(Nz*(p-1)+1)
% - Sum-factorized assembly, PCG predictor, matrix-free Schur with ichol prec
% - Tanh-refined nodal grids (affine hex elements), snapshots via your helpers:
%     write_vtu_now(case, snap#, t, Ux,Uy,Uz,P, xv_u,yv_u,zv_u, xv_p,yv_p,zv_p)
%     write_pvd(pvd_filename, vtu_files, times)
%     write_vtu_hex_vector(...)   (used inside write_vtu_now)
clear; clc;

%% ---------------- Parameters ----------------
% Discretization
Nx = 3; Ny = 3; Nz = 3;        % elements per direction
p  = 4;                        % velocity degree (>=2); pressure degree = p-1
assert(isscalar(p) && p==round(p) && p>=2, 'p must be integer >= 2');

% Physics & stepping
rho = 1.0;
Re  = 1000;   mu = 1/Re;
lidU = 1.0;
CFL = 0.9;   dt_cap = 0.1; dt_init = 1e-2; dt_grow = 1.5;
theta = 0.5;                     % CN for diffusion
rotational = true;               % rotational pressure update
massLumping = false;

% Tanh grid clustering (0 => uniform). Larger beta => stronger corner clustering.
beta = 2.0;

% Linear solvers
cgTol     = 1e-6;  cgMaxIt     = 500;  % predictor & Schur
cgTolMass = 1e-8;  cgMaxItMass = 500;

% Schur preconditioner
phiPrec = 'diag';               % 'ichol' | 'diag' | 'none'
ichol_drop = 1e-3; ichol_diagcomp = 0.0;

% Timestepping
maxSteps  = 1000;

% Snapshot control (write VTU every ~maxSteps/(nSnaps-1) steps, inclusive of first/last)
case_name = sprintf('cavity3d_Q%d_N%dx%dx%d', p, Nx, Ny, Nz);
nSnaps    = 200;                  % number of VTU files to produce
snap_idx  = unique(round(linspace(1, maxSteps, nSnaps)));
snap_ptr  = 1;
vtu_files = strings(numel(snap_idx),1);
snap_times= zeros(numel(snap_idx),1);

fprintf('phi precond: %s\n', lower(phiPrec));
fprintf('=== IPCS–CN 3D (Q%d–Q%d, tanh β=%.2f) — Re=%g, mu=%.3g, massLump=%d, rotational=%d ===\n', ...
        p, p-1, beta, Re, mu, massLumping, rotational);

%% ---------------- Grids (tanh-refined, nodal) ----------------
% Velocity grid has p sub-intervals per element; pressure has (p-1).
xv = tanh_refined_axis(Nx*p, beta);  yv = tanh_refined_axis(Ny*p, beta);  zv = tanh_refined_axis(Nz*p, beta);
xp = tanh_refined_axis(Nx*(p-1), beta); yp = tanh_refined_axis(Ny*(p-1), beta); zp = tanh_refined_axis(Nz*(p-1), beta);

nx = numel(xv); ny = numel(yv); nz = numel(zv);
nxp = numel(xp); nyp = numel(yp); nzp = numel(zp);

% Uniform reference element sizes used in operator scaling (affine hexes)
hx = 1/Nx; hy = 1/Ny; hz = 1/Nz;

% Indexers (x-fastest in storage)
idxV3 = @(i,j,k) sub2ind([nx,ny,nz], i,j,k);
idxP3 = @(i,j,k) sub2ind([nxp,nyp,nzp], i,j,k);

Nv = nx*ny*nz;  Np = nxp*nyp*nzp;

%% ---------------- 1D bases & Gauss for Qp / Q(p-1) ----------------
% Gauss on [0,1]
[t,w] = gauss_legendre(max(2*p, 2*(p-1))+1);   % generous quadrature
gp = 0.5*(t+1);   gw = 0.5*w;                  % map to [0,1]

% Velocity (degree p): qv = p+1 nodes; Pressure (p-1): qp = p nodes
qv = p+1; qp = p;
nodes_v = (0:p)/p;              % equispaced Lagrange nodes on [0,1]
nodes_p = (qp==1) * 0 + (qp>1) * ((0:qp-1)/(qp-1));   % handle qp=1 => degree 0

[PhV, DPhV] = lagrange_vandermonde(nodes_v, gp);   % size qv×ng
[PhP, DPhP] = lagrange_vandermonde(nodes_p, gp);   % size qp×ng

% Exact 1D blocks via quadrature
Mv = PhV * diag(gw) * PhV.';            % qv×qv
Kv = DPhV * diag(gw) * DPhV.';          % qv×qv
MvMp = PhV * diag(gw) * PhP.';          % qv×qp
GvMp = DPhV * diag(gw) * PhP.';         % qv×qp
MpMv = MvMp.';                          % qp×qv
MpGv = GvMp.';                          % qp×qv

%% ---------------- Boundary nodes (Dirichlet on velocity) ----------------
[iL,jL,kL] = ndgrid(1,   1:ny, 1:nz);  left  = idxV3(iL,jL,kL);
[iR,jR,kR] = ndgrid(nx,  1:ny, 1:nz);  right = idxV3(iR,jR,kR);
[iB,jB,kB] = ndgrid(1:nx,1,    1:nz);  bottom= idxV3(iB,jB,kB);
[iT,jT,kT] = ndgrid(1:nx,ny,   1:nz);  top   = idxV3(iT,jT,kT);
[iF,jF,kF] = ndgrid(1:nx,1:ny, 1);     front = idxV3(iF,jF,kF);
[iK,jK,kK] = ndgrid(1:nx,1:ny, nz);    back  = idxV3(iK,jK,kK);

vel_mask = false(Nv,1);
vel_mask(unique([left(:); right(:); bottom(:); top(:); front(:); back(:)])) = true;
v_bdry = find(vel_mask);  v_free = find(~vel_mask);

valUx = zeros(Nv,1); valUy = zeros(Nv,1); valUz = zeros(Nv,1);
valUx(top) = lidU;

p_pin = idxP3(1,1,1);
p_all = (1:Np).'; p_free = setdiff(p_all, p_pin);

%% ---------------- Assemble constant operators (sum-factorized) ----------------
% Local blocks sizes
qv3 = qv*qv*qv;  qp3 = qp*qp*qp;

% Mass & viscous (per component)
Mloc  = rho*(hx*hy*hz) * kron(kron(Mv, Mv), Mv);        % qv3×qv3
Kxloc = (hy*hz/hx) * kron(kron(Mv, Mv), Kv);
Kyloc = (hx*hz/hy) * kron(kron(Mv, Kv), Mv);
Kzloc = (hx*hy/hz) * kron(kron(Kv, Mv), Mv);
Kvisc = Kxloc + Kyloc + Kzloc;                           % qv3×qv3

% grad/div local blocks (orientations chosen so that G = -B^T)
Kxp0 = -(hy*hz) * kron(kron(MvMp, MvMp), GvMp);         % (qv3×qp3)
Kyp0 = -(hx*hz) * kron(kron(MvMp, GvMp), MvMp);
Kzp0 = -(hx*hy) * kron(kron(GvMp, MvMp), MvMp);

Kcx0 = +(hy*hz) * kron(kron(MpMv, MpMv), MpGv);         % (qp3×qv3)
Kcy0 = +(hx*hz) * kron(kron(MpMv, MpGv), MpMv);
Kcz0 = +(hx*hy) * kron(kron(MpGv, MpMv), MpMv);

% Globals
Mx = spalloc(Nv,Nv, (qv3*qv3)*Nx*Ny*Nz);  My = Mx;  Mz = Mx;
Kx = spalloc(Nv,Nv, (qv3*qv3)*Nx*Ny*Nz);  Ky = Kx;  Kz = Kx;
Gx = spalloc(Nv,Np, (qv3*qp3)*Nx*Ny*Nz);  Gy = Gx;  Gz = Gx;
Cx = spalloc(Np,Nv, (qp3*qv3)*Nx*Ny*Nz);  Cy = Cx;  Cz = Cx;

% Local-to-global velocity map cache for advection
VL = zeros(qv3, Nx*Ny*Nz);  eId = 0;

for ez = 1:Nz
  kz = (p*(ez-1)+1):(p*ez+1);
  for ey = 1:Ny
    jy = (p*(ey-1)+1):(p*ey+1);
    for ex = 1:Nx
      ix = (p*(ex-1)+1):(p*ex+1);
      eId = eId + 1;

      [II,JJ,KK] = ndgrid(ix, jy, kz);
      vLoc = idxV3(II,JJ,KK); vLoc = vLoc(:);          % qv3×1
      VL(:,eId) = vLoc;

      ip = ( (p-1)*(ex-1)+1 ):( (p-1)*ex + 1 );
      jp = ( (p-1)*(ey-1)+1 ):( (p-1)*ey + 1 );
      kp = ( (p-1)*(ez-1)+1 ):( (p-1)*ez + 1 );
      [IP,JP,KP] = ndgrid(ip,jp,kp);
      pLoc = idxP3(IP,JP,KP); pLoc = pLoc(:);          % qp3×1

      % mass + viscous (per component)
      Mx(vLoc,vLoc) = Mx(vLoc,vLoc) + Mloc;  My(vLoc,vLoc) = My(vLoc,vLoc) + Mloc;  Mz(vLoc,vLoc) = Mz(vLoc,vLoc) + Mloc;
      Kx(vLoc,vLoc) = Kx(vLoc,vLoc) + Kvisc; Ky(vLoc,vLoc) = Ky(vLoc,vLoc) + Kvisc; Kz(vLoc,vLoc) = Kz(vLoc,vLoc) + Kvisc;

      % grad/div blocks
      Gx(vLoc,pLoc) = Gx(vLoc,pLoc) + Kxp0; Gy(vLoc,pLoc) = Gy(vLoc,pLoc) + Kyp0; Gz(vLoc,pLoc) = Gz(vLoc,pLoc) + Kzp0;
      Cx(pLoc,vLoc) = Cx(pLoc,vLoc) + Kcx0; Cy(pLoc,vLoc) = Cy(pLoc,vLoc) + Kcy0; Cz(pLoc,vLoc) = Cz(pLoc,vLoc) + Kcz0;
    end
  end
end

% Free subsets for Schur / projection
Mx_f = Mx(v_free,v_free); My_f = My(v_free,v_free); Mz_f = Mz(v_free,v_free);
Bx_f = Gx(v_free,:);      By_f = Gy(v_free,:);      Bz_f = Gz(v_free,:);
Bx_free = Bx_f(:,p_free); By_free = By_f(:,p_free); Bz_free = Bz_f(:,p_free);
CxR = Cx(:,v_free); CyR = Cy(:,v_free); CzR = Cz(:,v_free);

%% ---------------- Precompute convective SF tables (Qp) ----------------
ng = numel(gp);
Xxx = cell(ng,1); Xdx = cell(ng,1);
Yyy = cell(ng,1); Ydy = cell(ng,1);
Zzz = cell(ng,1); Zdz = cell(ng,1);
for gx_i=1:ng, px=PhV(:,gx_i); dpx=DPhV(:,gx_i); Xxx{gx_i}=px*px.'; Xdx{gx_i}=px*dpx.'; end
for gy_i=1:ng, py=PhV(:,gy_i); dpy=DPhV(:,gy_i); Yyy{gy_i}=py*py.'; Ydy{gy_i}=py*dpy.'; end
for gz_i=1:ng, pz=PhV(:,gz_i); dpz=DPhV(:,gz_i); Zzz{gz_i}=pz*pz.'; Zdz{gz_i}=pz*dpz.'; end

%% ---------------- State ----------------
Ux = zeros(nx,ny,nz); Uy = zeros(nx,ny,nz); Uz = zeros(nx,ny,nz);
Ux(:,ny,:) = lidU;                           % impose lid on initial guess (y = 1 face)
P  = zeros(Np,1);

%% ---------------- Schur preconditioner (one-time) ----------------
% Cholesky of velocity mass on free set
LxM = chol(Mx_f,'lower'); UxM = LxM';
LyM = chol(My_f,'lower'); UyM = LyM';
LzM = chol(Mz_f,'lower'); UzM = LzM';

Minv_x = @(v) (UxM \ (LxM \ v));
Minv_y = @(v) (UyM \ (LyM \ v));
Minv_z = @(v) (UzM \ (LzM \ v));

% Explicit reduced Schur (SPD) for preconditioner: S = Σ Bᵀ M^{-1} B
MXinvBx = Minv_x(Bx_free); MYinvBy = Minv_y(By_free); MZinvBz = Minv_z(Bz_free);
Lp_red_exp = Bx_free.'*MXinvBx + By_free.'*MYinvBy + Bz_free.'*MZinvBz;
Lp_red_exp = 0.5*(Lp_red_exp + Lp_red_exp.');

M1_phi=[]; M2_phi=[];
switch lower(phiPrec)
  case 'ichol'
    setup.type='ict'; setup.droptol=ichol_drop; if ichol_diagcomp>0, setup.diagcomp=ichol_diagcomp; end
    try
      Lphi = ichol(Lp_red_exp, setup);
      M1_phi = Lphi; M2_phi = Lphi';
      fprintf('phi precond: ichol (droptol=%.1e, diagcomp=%g)\n', ichol_drop, ichol_diagcomp);
    catch
      warning('ichol failed; falling back to Jacobi.');
      d = max(1e-15, diag(Lp_red_exp)); M1_phi = spdiags(d,0,length(d),length(d)); M2_phi=[];
    end
  case 'diag'
    d = max(1e-15, diag(Lp_red_exp)); M1_phi = spdiags(d,0,length(d),length(d)); M2_phi=[];
    fprintf('phi precond: Jacobi.\n');
  otherwise
    fprintf('phi precond: none.\n');
end

% Matrix-free Schur matvec (SPD)
Aphi = @(pr) ( Bx_free.'*Minv_x(Bx_free*pr) + By_free.'*Minv_y(By_free*pr) + Bz_free.'*Minv_z(Bz_free*pr) );

% Build 3D stacks (qv x qv x ng) for MEX
Xxx3 = zeros(qv,qv,ng); Xdx3 = zeros(qv,qv,ng);
Yyy3 = zeros(qv,qv,ng); Ydy3 = zeros(qv,qv,ng);
Zzz3 = zeros(qv,qv,ng); Zdz3 = zeros(qv,qv,ng);
for g=1:ng, Xxx3(:,:,g)=Xxx{g}; Xdx3(:,:,g)=Xdx{g}; end
for g=1:ng, Yyy3(:,:,g)=Yyy{g}; Ydy3(:,:,g)=Ydy{g}; end
for g=1:ng, Zzz3(:,:,g)=Zzz{g}; Zdz3(:,:,g)=Zdz{g}; end
VL_i32 = int32(VL);

%% ---------------- Time loop ----------------
dt_prev = min(dt_cap, dt_init); tNow = 0;
Nadv_prev_x = zeros(Nv,1); Nadv_prev_y = zeros(Nv,1); Nadv_prev_z = zeros(Nv,1);

for it = 1:maxSteps
  % --- dt
  umax = max(1e-12, max( sqrt(Ux(:).^2 + Uy(:).^2 + Uz(:).^2) ));
  hmin = min([hx,hy,hz])/(p+1);                 % CFL for degree p
  dt_cfl = CFL * hmin / umax;
  dt = min([dt_cfl, dt_cap, dt_grow*dt_prev]); if it==1, dt=min(dt,dt_init); end
  dt_prev = dt; alpha = 1/dt;

  % --- Explicit advection (AB2)
  % ---------- explicit advection (AB2) via MEX matvec ----------
   [Nx_adv, Ny_adv, Nz_adv] = advect_matvec_qp_mex( ...
  Ux(:), Uy(:), Uz(:), VL_i32, ...
  Xxx3, Xdx3, Yyy3, Ydy3, Zzz3, Zdz3, PhV, gw(:), hx, hy, hz, rho);

Nadv_x = Nx_adv; Nadv_y = Ny_adv; Nadv_z = Nz_adv;
    
    if it==1
      Radv_x = Nadv_x; Radv_y = Nadv_y; Radv_z = Nadv_z;
    else
      Radv_x = 1.5*Nadv_x - 0.5*Nadv_prev_x;
      Radv_y = 1.5*Nadv_y - 0.5*Nadv_prev_y;
      Radv_z = 1.5*Nadv_z - 0.5*Nadv_prev_z;
    end
    Nadv_prev_x = Nadv_x; Nadv_prev_y = Nadv_y; Nadv_prev_z = Nadv_z;


  % Residuals and AB2 blend
  Uxv = Ux(:); Uyv = Uy(:); Uzv = Uz(:);
  % Nadv_x = Kadv * Uxv;  Nadv_y = Kadv * Uyv;  Nadv_z = Kadv * Uzv;
  % if it==1
  %   Radv_x = Nadv_x; Radv_y = Nadv_y; Radv_z = Nadv_z;
  % else
  %   Radv_x = 1.5*Nadv_x - 0.5*Nadv_prev_x;
  %   Radv_y = 1.5*Nadv_y - 0.5*Nadv_prev_y;
  %   Radv_z = 1.5*Nadv_z - 0.5*Nadv_prev_z;
  % end
  % Nadv_prev_x = Nadv_x; Nadv_prev_y = Nadv_y; Nadv_prev_z = Nadv_z;

  % --- Predictor (per component): (αM + θμK) u* = αM u^n − (1−θ)μK u^n − Radv − G p^n
  Axx = 0.5*((alpha*Mx + theta*mu*Kx) + (alpha*Mx + theta*mu*Kx)');
  Ayy = 0.5*((alpha*My + theta*mu*Ky) + (alpha*My + theta*mu*Ky)');
  Azz = 0.5*((alpha*Mz + theta*mu*Kz) + (alpha*Mz + theta*mu*Kz)');

  rhsUx = alpha*(Mx*Uxv) - (1-theta)*mu*(Kx*Uxv) - Radv_x - (Gx*P);
  rhsUy = alpha*(My*Uyv) - (1-theta)*mu*(Ky*Uyv) - Radv_y - (Gy*P);
  rhsUz = alpha*(Mz*Uzv) - (1-theta)*mu*(Kz*Uzv) - Radv_z - (Gz*P);

  [Axx_bc, rhsUx_bc] = apply_spd_dirichlet_component(Axx, rhsUx, v_bdry, valUx);
  [Ayy_bc, rhsUy_bc] = apply_spd_dirichlet_component(Ayy, rhsUy, v_bdry, valUy);
  [Azz_bc, rhsUz_bc] = apply_spd_dirichlet_component(Azz, rhsUz, v_bdry, valUz);

  [Ux_star,~,~,itX] = pcg(Axx_bc, rhsUx_bc, cgTol, cgMaxIt);
  [Uy_star,~,~,itY] = pcg(Ayy_bc, rhsUy_bc, cgTol, cgMaxIt);
  [Uz_star,~,~,itZ] = pcg(Azz_bc, rhsUz_bc, cgTol, cgMaxIt);

  % --- Poisson (reduced): (Bᵀ M^{-1} B) dp = - α * div(u*)
  rhs_p_full = alpha * ( Cx*Ux_star + Cy*Uy_star + Cz*Uz_star );
  rhs_red = rhs_p_full(p_free);

  [dp_red,flagP,relP,itP] = pcg(Aphi, -rhs_red, cgTol, cgMaxIt, M1_phi, M2_phi);
  if flagP~=0
    fprintf('  [warn] Schur PCG flag=%d, relres=%.2e, it=%d\n', flagP, relP, itP);
  end
  dp = zeros(Np,1); dp(p_free)=dp_red; dp(p_pin)=0;

  % --- Projection
  gx = Gx*dp; gy = Gy*dp; gz = Gz*dp;
  Ux_new = Ux_star; Uy_new = Uy_star; Uz_new = Uz_star;
  Ux_new(v_free) = Ux_star(v_free) - (1/alpha) * Minv_x( gx(v_free) );
  Uy_new(v_free) = Uy_star(v_free) - (1/alpha) * Minv_y( gy(v_free) );
  Uz_new(v_free) = Uz_star(v_free) - (1/alpha) * Minv_z( gz(v_free) );
  Ux_new(v_bdry) = valUx(v_bdry); Uy_new(v_bdry) = valUy(v_bdry); Uz_new(v_bdry) = valUz(v_bdry);

  % --- Pressure update
  if rotational
    P_new = P + dp + mu * ( Cx*Ux_star + Cy*Uy_star + Cz*Uz_star );
  else
    P_new = P + dp;
  end
  P_new(p_pin) = 0;

  % accept & reshape back to grids
  dU = norm([Ux_new-Uxv; Uy_new-Uyv; Uz_new-Uzv]);
  Ux = reshape(Ux_new,[nx,ny,nz]);
  Uy = reshape(Uy_new,[nx,ny,nz]);
  Uz = reshape(Uz_new,[nx,ny,nz]);
  P  = P_new;  tNow = tNow + dt;

  % --- Snapshot?
  if snap_ptr <= numel(snap_idx) && it == snap_idx(snap_ptr)
    % P is Q(p-1) vector; helper prolongs to Qp grid internally.
    vtu_files(snap_ptr) = string(write_vtu_now(case_name, snap_ptr, tNow, ...
                               Ux,Uy,Uz,P, xv,yv,zv, xp,yp,zp));
    snap_times(snap_ptr) = tNow;
    snap_ptr = snap_ptr + 1;
  end

  % diagnostics
  div_norm = norm( Cx*Ux_new + Cy*Uy_new + Cz*Uz_new, 2 );
  fprintf('it %4d : dt=%.3e  ||ΔU||=%.3e  ||div||_2=%.3e | pcg it: (Ux*,Uy*,Uz*,φ)=(%d,%d,%d,%d)\n', ...
          it, dt, dU, div_norm, itX, itY, itZ, itP);
end

% Write PVD index
write_pvd(sprintf('%s.pvd', case_name), vtu_files, snap_times);
fprintf('Wrote %d VTUs and %s\n', numel(snap_idx), sprintf('%s.pvd', case_name));
fprintf('Done.\n');

%% =================== Helpers (local) ===================

function [A_bc, rhs_bc] = apply_spd_dirichlet_component(A, rhs, v_bdry, val)
  idx = v_bdry(:);
  bc  = val(idx);
  rhs = rhs - A(:,idx) * bc;
  A(:,idx) = 0; A(idx,:) = 0;
  A = A + sparse(idx,idx,1,size(A,1),size(A,2));
  rhs(idx) = bc;
  A_bc = 0.5*(A + A.');    % ensure symmetry for PCG
  rhs_bc = rhs;
end

function x = tanh_refined_axis(Nsub, beta)
% Nsub subintervals on [0,1]; returns Nsub+1 nodes. beta=0 -> uniform
  if Nsub<=0, x = 0; return; end
  s = linspace(-1,1,Nsub+1);
  if beta==0
    x = (s+1)/2;
  else
    x = (tanh(beta*s)/tanh(beta) + 1)/2;
  end
  x = x(:).';
end

function [Phi, DPhi] = lagrange_vandermonde(nodes, xg)
% Evaluate 1D Lagrange basis (and derivatives) at points xg using monomials.
% nodes: 1×q, xg: 1×ng  => Phi (q×ng), DPhi (q×ng)
  nodes = nodes(:); q = numel(nodes);
  xg = xg(:).'; ng = numel(xg);

  % Vandermonde at nodes and its inverse
  V = zeros(q,q);
  for k = 1:q
    V(:,k) = nodes.^(k-1);
  end
  A = V \ eye(q);              % columns = monomial coeffs of each Lagrange basis

  % Vandermonde at eval points and its derivative
  Vg  = zeros(ng,q);
  Vdg = zeros(ng,q);
  for k = 1:q
    Vg(:,k)  = xg.^(k-1);
    if k==1
      Vdg(:,k) = 0;
    else
      Vdg(:,k) = (k-1) * xg.^(k-2);
    end
  end

  Phi  = (Vg  * A).';          % q×ng
  DPhi = (Vdg * A).';          % q×ng
end

function [x,w]=gauss_legendre(n)
  k=(1:n-1)'; b=k./sqrt(4*k.^2-1); J=diag(b,1)+diag(b,-1);
  [V,D]=eig(J); x=diag(D); [x,p]=sort(x); V=V(:,p); w=2*(V(1,:).^2)';
  x=x(:); w=w(:);
end
