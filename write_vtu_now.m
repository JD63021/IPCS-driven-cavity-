function fname = write_vtu_now(case_name, snap_id, tcur, Ux,Uy,Uz,Pq, xv_u,yv_u,zv_u, xv_p,yv_p,zv_p)
% Prolong P(Q_{p-1}) to the Qp grid for a single-file VTU (Velocity+Pressure).
nux=numel(xv_u); nuy=numel(yv_u); nuz=numel(zv_u);
npx=numel(xv_p); npy=numel(yv_p); npz=numel(zv_p);
Uxg=reshape(Ux,[nux,nuy,nuz]); Uyg=reshape(Uy,[nux,nuy,nuz]); Uzg=reshape(Uz,[nux,nuy,nuz]);
[Xp,Yp,Zp]=ndgrid(xv_p,yv_p,zv_p);
[Xu,Yu,Zu]=ndgrid(xv_u,yv_u,zv_u);
Pgrid_p=reshape(Pq,[npx,npy,npz]);
Pq2 = interpn(Xp,Yp,Zp, Pgrid_p, Xu,Yu,Zu, 'linear'); Pq2 = Pq2 - mean(Pq2(:));
fname=sprintf('%s_BDF2_%04d.vtu', case_name, snap_id);
write_vtu_hex_vector(xv_u,yv_u,zv_u, Uxg,Uyg,Uzg, Pq2, fname);
end