#pragma once

#include <math/gpu_eigen_libs.cuh>
#include <cmath>

namespace gipc::ee
{
// Recover the low part of c*d. A single fused subtraction can otherwise
// produce a spurious normal even for two identical edge directions.
__device__ __forceinline__ double diff_products(double a, double b, double c, double d)
{
    const double cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

__device__ __forceinline__ double3 cross(const double3& a, const double3& b)
{
    return make_double3(diff_products(a.y, b.z, a.z, b.y),
                        diff_products(a.z, b.x, a.x, b.z),
                        diff_products(a.x, b.y, a.y, b.x));
}

// Both the BVH and ACCD use the original PP/PE/EE feature numbers.
// The two closest points are a0 + s*u and b0 + t*v.
__device__ __forceinline__ int closest_feature(const double3& a0,
                                                const double3& a1,
                                                const double3& b0,
                                                const double3& b1)
{
    using namespace __GEIGEN__;
    const double3 u = __minus(a1, a0);
    const double3 v = __minus(b1, b0);
    const double3 w = __minus(a0, b0);
    const double a = __squaredNorm(u);
    const double b = __v_vec_dot(u, v);
    const double c = __squaredNorm(v);
    const double d = __v_vec_dot(u, w);
    const double e = __v_vec_dot(v, w);

    double det = a * c - b * b;
    double sn  = b * e - c * d;
    double tn  = a * e - b * d;
    // sin^2(angle) <= sqrt(DBL_EPSILON) switches arithmetic, not features.
    // A small but nonzero determinant can still mean two interior points.
    if(det <= 0x1p-26 * a * c)
    {
        const double3 n = ee::cross(u, v);
        det = __squaredNorm(n);
        sn  = __v_vec_dot(ee::cross(v, w), n);
        tn  = __v_vec_dot(ee::cross(u, w), n);
    }

    int feature = 8;
    if(sn <= 0.0)
    {
        tn = e;
        det = c;
        feature = 2;
    }
    else if(sn >= det)
    {
        tn = e + b;
        det = c;
        feature = 5;
    }
    if(tn <= 0.0)
        return d >= 0.0 ? 0 : (-d >= a ? 3 : 6);
    if(tn >= det)
        return b <= d ? 1 : (b - d >= a ? 4 : 7);
    return feature;
}

// Distance between the supporting lines, only for an interior EE pair.
__device__ __forceinline__ double distance_squared(const double3& a0,
                                                   const double3& a1,
                                                   const double3& b0,
                                                   const double3& b1)
{
    using namespace __GEIGEN__;
    const double3 n = ee::cross(__minus(a1, a0), __minus(b1, b0));
    const double triple = __v_vec_dot(__minus(b0, a0), n);
    return triple * triple / __squaredNorm(n);
}
}  // namespace gipc::ee
