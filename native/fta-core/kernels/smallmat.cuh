// smallmat part (A2): register-resident fixed-size vector/matrix/quaternion types for sim kernels.
// Sizes are template constants, every loop is fully unrolled, no heap, no dynamic indexing after
// unrolling. Solves are straight-line code: Cholesky for SPD systems (mass matrices, contact
// Delassus blocks) and LU with branch-free partial pivoting (select-swaps, no divergent branch).
#pragma once
#include "common.cuh"

template <typename T, int N>
struct SVec {
    T v[N];
    FTA_HD T& operator[](int i) { return v[i]; }
    FTA_HD const T& operator[](int i) const { return v[i]; }
};
template <typename T, int R, int C>
struct SMat {
    T m[R][C];  // row-major
    FTA_HD T* operator[](int r) { return m[r]; }
    FTA_HD const T* operator[](int r) const { return m[r]; }
};

template <typename T, int N>
FTA_HD SVec<T, N> operator+(SVec<T, N> a, const SVec<T, N>& b) {
#pragma unroll
    for (int i = 0; i < N; ++i) a[i] += b[i];
    return a;
}
template <typename T, int N>
FTA_HD SVec<T, N> operator-(SVec<T, N> a, const SVec<T, N>& b) {
#pragma unroll
    for (int i = 0; i < N; ++i) a[i] -= b[i];
    return a;
}
template <typename T, int N>
FTA_HD SVec<T, N> operator*(T s, SVec<T, N> a) {
#pragma unroll
    for (int i = 0; i < N; ++i) a[i] *= s;
    return a;
}
template <typename T, int N>
FTA_HD T sdot(const SVec<T, N>& a, const SVec<T, N>& b) {
    T s = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) s += a[i] * b[i];
    return s;
}
template <typename T>
FTA_HD SVec<T, 3> scross(const SVec<T, 3>& a, const SVec<T, 3>& b) {
    return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}
template <typename T, int R, int C>
FTA_HD SVec<T, R> smatvec(const SMat<T, R, C>& A, const SVec<T, C>& x) {
    SVec<T, R> y;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        T s = 0;
#pragma unroll
        for (int c = 0; c < C; ++c) s += A[r][c] * x[c];
        y[r] = s;
    }
    return y;
}
template <typename T, int R, int K, int C>
FTA_HD SMat<T, R, C> smatmul(const SMat<T, R, K>& A, const SMat<T, K, C>& B) {
    SMat<T, R, C> Y;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) {
            T s = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) s += A[r][k] * B[k][c];
            Y[r][c] = s;
        }
    return Y;
}
template <typename T, int R, int C>
FTA_HD SMat<T, C, R> stranspose(const SMat<T, R, C>& A) {
    SMat<T, C, R> Y;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) Y[c][r] = A[r][c];
    return Y;
}

// In-place Cholesky A = L L^T (lower) then solve A x = b. SPD input; straight-line code.
template <typename T, int N>
FTA_HD SVec<T, N> schol_solve(SMat<T, N, N> A, SVec<T, N> b) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        T d = A[j][j];
#pragma unroll
        for (int k = 0; k < j; ++k) d -= A[j][k] * A[j][k];
        T l = sqrt(d), il = T(1) / l;
        A[j][j] = l;
#pragma unroll
        for (int i = j + 1; i < N; ++i) {
            T s = A[i][j];
#pragma unroll
            for (int k = 0; k < j; ++k) s -= A[i][k] * A[j][k];
            A[i][j] = s * il;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {  // L y = b
        T s = b[i];
#pragma unroll
        for (int k = 0; k < i; ++k) s -= A[i][k] * b[k];
        b[i] = s / A[i][i];
    }
#pragma unroll
    for (int i = N - 1; i >= 0; --i) {  // L^T x = y
        T s = b[i];
#pragma unroll
        for (int k = i + 1; k < N; ++k) s -= A[k][i] * b[k];
        b[i] = s / A[i][i];
    }
    return b;
}

// LU with partial pivoting where the pivot search and the row swap are selects over all rows
// (no data-dependent branch, so a warp never diverges), then forward/back substitution.
template <typename T, int N>
FTA_HD SVec<T, N> slu_solve(SMat<T, N, N> A, SVec<T, N> b) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        int p = j;
        T best = A[j][j] < T(0) ? -A[j][j] : A[j][j];
#pragma unroll
        for (int i = j + 1; i < N; ++i) {
            T a = A[i][j] < T(0) ? -A[i][j] : A[i][j];
            bool take = a > best;
            best = take ? a : best;
            p = take ? i : p;
        }
#pragma unroll
        for (int i = j; i < N; ++i) {  // swap rows j and p via selects
            bool sw = i == p;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                T rj = A[j][c], ri = A[i][c];
                A[j][c] = sw ? ri : rj;
                A[i][c] = sw ? rj : ri;
            }
            T bj = b[j], bi = b[i];
            b[j] = sw ? bi : bj;
            b[i] = sw ? bj : bi;
        }
        T inv = T(1) / A[j][j];
#pragma unroll
        for (int i = j + 1; i < N; ++i) {
            T f = A[i][j] * inv;
#pragma unroll
            for (int c = j; c < N; ++c) A[i][c] -= f * A[j][c];
            b[i] -= f * b[j];
        }
    }
#pragma unroll
    for (int i = N - 1; i >= 0; --i) {
        T s = b[i];
#pragma unroll
        for (int k = i + 1; k < N; ++k) s -= A[i][k] * b[k];
        b[i] = s / A[i][i];
    }
    return b;
}

// Quaternions (w, x, y, z)
template <typename T>
struct SQuat { T w, x, y, z; };
template <typename T>
FTA_HD SQuat<T> qmul(SQuat<T> a, SQuat<T> b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
template <typename T>
FTA_HD SQuat<T> qnormalize(SQuat<T> q) {
    T n = T(1) / sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w * n, q.x * n, q.y * n, q.z * n};
}
// rotate v by unit q: v + 2 w (u x v) + 2 u x (u x v)
template <typename T>
FTA_HD SVec<T, 3> qrotate(SQuat<T> q, SVec<T, 3> v) {
    SVec<T, 3> u = {{q.x, q.y, q.z}};
    SVec<T, 3> t = T(2) * scross(u, v);
    return v + (q.w * t) + scross(u, t);
}
