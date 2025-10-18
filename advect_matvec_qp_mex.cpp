// advect_matvec_qp_mex.cpp (FIXED)
// [Nadvx, Nadvy, Nadvz] = advect_matvec_qp_mex(Uxv, Uyv, Uzv, VL, ...
//     Xxx, Xdx, Yyy, Ydy, Zzz, Zdz, PhV, gw, hx, hy, hz, rho)

#include "mex.h"
#include <vector>
#include <algorithm>

static inline mwIndex idx3(mwIndex i, mwIndex j, mwIndex k, mwSize n1, mwSize n2) {
    // 0-based, x-fastest: i in [0..n1-1], j in [0..n2-1], k in [0..n3-1]
    return i + j*n1 + k*n1*n2;
}

// ----- Column-major aware mode products -----
// T(i,j,k) = sum_a X(i,a)*U(a,j,k)  with X,qv x qv (col-major)
static void mode1_mul(const double* X, const double* U, double* T, mwSize qv) {
    for (mwSize k=0;k<qv;++k) {
        for (mwSize j=0;j<qv;++j) {
            for (mwSize i=0;i<qv;++i) {
                double s=0.0;
                for (mwSize a=0;a<qv;++a) {
                    // X(i,a) -> X[i + a*qv]
                    s += X[i + a*qv] * U[idx3(a,j,k,qv,qv)];
                }
                T[idx3(i,j,k,qv,qv)] = s;
            }
        }
    }
}

// T(i,j,k) = sum_b Y(j,b)*U(i,b,k)
static void mode2_mul(const double* Y, const double* U, double* T, mwSize qv) {
    for (mwSize k=0;k<qv;++k) {
        for (mwSize j=0;j<qv;++j) {
            for (mwSize i=0;i<qv;++i) {
                double s=0.0;
                for (mwSize b=0;b<qv;++b) {
                    // Y(j,b) -> Y[j + b*qv]
                    s += Y[j + b*qv] * U[idx3(i,b,k,qv,qv)];
                }
                T[idx3(i,j,k,qv,qv)] = s;
            }
        }
    }
}

// T(i,j,k) = sum_c Z(k,c)*U(i,j,c)
static void mode3_mul(const double* Z, const double* U, double* T, mwSize qv) {
    for (mwSize k=0;k<qv;++k) {
        for (mwSize j=0;j<qv;++j) {
            for (mwSize i=0;i<qv;++i) {
                double s=0.0;
                for (mwSize c=0;c<qv;++c) {
                    // Z(k,c) -> Z[k + c*qv]
                    s += Z[k + c*qv] * U[idx3(i,j,c,qv,qv)];
                }
                T[idx3(i,j,k,qv,qv)] = s;
            }
        }
    }
}

// Sum-factorized evaluation: sum_{i,j,k} Phx(i)*Phy(j)*Phz(k)*U(i,j,k)
static double eval_at_gp(const double* U, const double* Phx, const double* Phy, const double* Phz, mwSize qv) {
    // First contract over i
    std::vector<double> t1(qv*qv,0.0); // (j,k)
    for (mwSize k=0;k<qv;++k) {
        for (mwSize j=0;j<qv;++j) {
            double s=0.0;
            for (mwSize i=0;i<qv;++i) s += Phx[i]*U[idx3(i,j,k,qv,qv)];
            t1[j + k*qv] = s;
        }
    }
    // then over j
    std::vector<double> t2(qv,0.0);
    for (mwSize k=0;k<qv;++k) {
        double s=0.0;
        for (mwSize j=0;j<qv;++j) s += Phy[j]*t1[j + k*qv];
        t2[k] = s;
    }
    // then over k
    double ax=0.0;
    for (mwSize k=0;k<qv;++k) ax += Phz[k]*t2[k];
    return ax;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 16) mexErrMsgTxt("Expected 16 inputs.");
    if (nlhs != 3)  mexErrMsgTxt("Expected 3 outputs.");

    const double* Uxv = mxGetPr(prhs[0]);
    const double* Uyv = mxGetPr(prhs[1]);
    const double* Uzv = mxGetPr(prhs[2]);

    const mxArray* VLmx = prhs[3];
    const mxArray* Xxxmx = prhs[4];
    const mxArray* Xdxmx = prhs[5];
    const mxArray* Yyymx = prhs[6];
    const mxArray* Ydymx = prhs[7];
    const mxArray* Zzzmx = prhs[8];
    const mxArray* Zdzmx = prhs[9];

    const double* PhV = mxGetPr(prhs[10]); // qv x ng
    const double* gw  = mxGetPr(prhs[11]); // ng x 1
    const double hx   = mxGetScalar(prhs[12]);
    const double hy   = mxGetScalar(prhs[13]);
    const double hz   = mxGetScalar(prhs[14]);
    const double rho  = mxGetScalar(prhs[15]);

    // Basic size checks
    mwSize Nv = mxGetNumberOfElements(prhs[0]);
    if (mxGetNumberOfElements(prhs[1]) != Nv || mxGetNumberOfElements(prhs[2]) != Nv)
        mexErrMsgTxt("Uxv, Uyv, Uzv must have same length.");

    const mwSize* dX = mxGetDimensions(Xdxmx); // qv x qv x ng
    if (mxGetNumberOfDimensions(Xdxmx) != 3) mexErrMsgTxt("Xdx must be 3D.");
    mwSize qv = dX[0], qv2 = dX[1], ng = dX[2];
    if (qv != qv2) mexErrMsgTxt("Xdx must be qv x qv x ng.");
    auto dims_ok = [&](const mxArray* A){ const mwSize* d = mxGetDimensions(A); return (d[0]==qv && d[1]==qv && d[2]==ng); };
    if (!dims_ok(Xxxmx) || !dims_ok(Yyymx) || !dims_ok(Ydymx) || !dims_ok(Zzzmx) || !dims_ok(Zdzmx))
        mexErrMsgTxt("All 3D operator stacks must be qv x qv x ng.");

    const mwSize* dVL = mxGetDimensions(VLmx); // qv^3 x nEls
    if (mxGetM(VLmx) != qv*qv*qv) mexErrMsgTxt("VL rows must be qv^3.");
    mwSize qv3 = qv*qv*qv;
    mwSize nEls = dVL[1];

    // outputs
    plhs[0] = mxCreateDoubleMatrix(Nv, 1, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(Nv, 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(Nv, 1, mxREAL);
    double* Nadvx = mxGetPr(plhs[0]);
    double* Nadvy = mxGetPr(plhs[1]);
    double* Nadvz = mxGetPr(plhs[2]);
    std::fill(Nadvx, Nadvx+Nv, 0.0);
    std::fill(Nadvy, Nadvy+Nv, 0.0);
    std::fill(Nadvz, Nadvz+Nv, 0.0); // FIXED

    // Access raw data
    const double* Xxx = mxGetPr(Xxxmx);
    const double* Xdx = mxGetPr(Xdxmx);
    const double* Yyy = mxGetPr(Yyymx);
    const double* Ydy = mxGetPr(Ydymx);
    const double* Zzz = mxGetPr(Zzzmx);
    const double* Zdz = mxGetPr(Zdzmx);

    auto slice = [&](const double* A, mwIndex g)->const double* {
        return A + g*qv*qv; // qv-by-qv block, column-major
    };

    const int* VL = (const int*) mxGetData(VLmx); // int32, 1-based

    // element workspaces
    std::vector<double> Ue_x(qv3), Ue_y(qv3), Ue_z(qv3);
    std::vector<double> Fe_x(qv3), Fe_y(qv3), Fe_z(qv3);
    std::vector<double> T1(qv3), T2(qv3), T3(qv3);
    std::vector<double> S1(qv3), S2(qv3), S3(qv3);

    for (mwIndex e=0; e<nEls; ++e) {
        // gather local dofs
        for (mwIndex r=0; r<qv3; ++r) {
            mwIndex gi = (mwIndex)VL[r + e*qv3] - 1; // 0-based global index
            Ue_x[r] = Uxv[gi];
            Ue_y[r] = Uyv[gi];
            Ue_z[r] = Uzv[gi];
            Fe_x[r] = Fe_y[r] = Fe_z[r] = 0.0;
        }

        // loop Gauss points
        for (mwIndex gz=0; gz<ng; ++gz) {
            const double* Zzz_g = slice(Zzz, gz);
            const double* Zdz_g = slice(Zdz, gz);
            const double* Phz   = PhV + gz*qv;

            for (mwIndex gy=0; gy<ng; ++gy) {
                const double* Yyy_g = slice(Yyy, gy);
                const double* Ydy_g = slice(Ydy, gy);
                const double* Phy   = PhV + gy*qv;

                for (mwIndex gx=0; gx<ng; ++gx) {
                    const double* Xxx_g = slice(Xxx, gx);
                    const double* Xdx_g = slice(Xdx, gx);
                    const double* Phx   = PhV + gx*qv;

                    const double wJ = gw[gx]*gw[gy]*gw[gz] * (hx*hy*hz);

                    // a = (ax,ay,az) at gp
                    const double ax = eval_at_gp(Ue_x.data(), Phx, Phy, Phz, qv);
                    const double ay = eval_at_gp(Ue_y.data(), Phx, Phy, Phz, qv);
                    const double az = eval_at_gp(Ue_z.data(), Phx, Phy, Phz, qv);

                    const double sx = (rho*wJ)*(ax/hx);
                    const double sy = (rho*wJ)*(ay/hy);
                    const double sz = (rho*wJ)*(az/hz);

                    // ----- component x
                    mode1_mul(Xdx_g, Ue_x.data(), T1.data(), qv);
                    mode2_mul(Yyy_g, T1.data(),   T2.data(), qv);
                    mode3_mul(Zzz_g, T2.data(),   T3.data(), qv); // T3

                    mode1_mul(Xxx_g, Ue_x.data(), S1.data(), qv);
                    mode2_mul(Ydy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zzz_g, S2.data(),   S3.data(), qv); // S3

                    mode1_mul(Xxx_g, Ue_x.data(), S1.data(), qv);
                    mode2_mul(Yyy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zdz_g, S2.data(),   S1.data(), qv); // S1

                    for (mwIndex r=0;r<qv3;++r) Fe_x[r] += sx*T3[r] + sy*S3[r] + sz*S1[r];

                    // ----- component y
                    mode1_mul(Xdx_g, Ue_y.data(), T1.data(), qv);
                    mode2_mul(Yyy_g, T1.data(),   T2.data(), qv);
                    mode3_mul(Zzz_g, T2.data(),   T3.data(), qv);

                    mode1_mul(Xxx_g, Ue_y.data(), S1.data(), qv);
                    mode2_mul(Ydy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zzz_g, S2.data(),   S3.data(), qv);

                    mode1_mul(Xxx_g, Ue_y.data(), S1.data(), qv);
                    mode2_mul(Yyy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zdz_g, S2.data(),   S1.data(), qv);

                    for (mwIndex r=0;r<qv3;++r) Fe_y[r] += sx*T3[r] + sy*S3[r] + sz*S1[r];

                    // ----- component z
                    mode1_mul(Xdx_g, Ue_z.data(), T1.data(), qv);
                    mode2_mul(Yyy_g, T1.data(),   T2.data(), qv);
                    mode3_mul(Zzz_g, T2.data(),   T3.data(), qv);

                    mode1_mul(Xxx_g, Ue_z.data(), S1.data(), qv);
                    mode2_mul(Ydy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zzz_g, S2.data(),   S3.data(), qv);

                    mode1_mul(Xxx_g, Ue_z.data(), S1.data(), qv);
                    mode2_mul(Yyy_g, S1.data(),   S2.data(), qv);
                    mode3_mul(Zdz_g, S2.data(),   S1.data(), qv);

                    for (mwIndex r=0;r<qv3;++r) Fe_z[r] += sx*T3[r] + sy*S3[r] + sz*S1[r];
                }
            }
        }

        // scatter-add
        for (mwIndex r=0; r<qv3; ++r) {
            mwIndex gi = (mwIndex)VL[r + e*qv3] - 1;
            Nadvx[gi] += Fe_x[r];
            Nadvy[gi] += Fe_y[r];
            Nadvz[gi] += Fe_z[r];
        }
    }
}
