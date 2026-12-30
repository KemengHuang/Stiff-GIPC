#include <linear_system/solver/pcg_solver.h>
#include <gipc/utils/timer.h>
#include <gipc/statistics.h>
#include <cuda_tools/cuda_tools.h>
#include <cuda_tools/cuda_cub_wrappers.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>



__global__ void PCG_vdv_Reduction(double* squeue, const double* a, const double* b, int numbers)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;
    int valid_items = min(numbers - idof, static_cast<int>(blockDim.x));
    double temp = idx < numbers ? a[idx] * b[idx] : 0.0;

    using BlockReduce = cub::BlockReduce<double, 256>;
    __shared__ typename BlockReduce::TempStorage storage;
    temp = BlockReduce(storage).Sum(temp, valid_items);
    if(threadIdx.x == 0)
        squeue[blockIdx.x] = temp;
}



__global__ void update_vector_dx_r(
    double* dx, double* r, const double* c, const double* q, double alpha, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    dx[idx] = dx[idx] + alpha * c[idx];
    r[idx]  = r[idx] - alpha * q[idx];
}

__global__ void update_vector_c(
    double* c, const double* s, double beta, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    c[idx] = s[idx] + beta * c[idx];
}


double My_PCG_General_v_v_Reduction_Algorithm(double*       partials,
                                              const double* A,
                                              const double* B,
                                              double*       result_output,
                                              int           vertexNum)
{

    int numbers = vertexNum;
    if(numbers < 1)
        return 0;
    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    PCG_vdv_Reduction<<<blockNum, threadNum>>>(partials, A, B, numbers);
    cudatool::DeviceReduce().Sum(partials, result_output, blockNum);

    double result = 0.0;
    CUDA_SAFE_CALL(
        cudaMemcpy(&result, result_output, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
}

namespace gipc
{
PCGSolver::PCGSolver(const PCGSolverConfig& cfg)
    : m_config(cfg)
{
}
SizeT PCGSolver::solve(cudatool::DenseVectorView<Float>  x,
                       cudatool::CDenseVectorView<Float> b)
{
    Timer timer{"pcg"};

    x.buffer_view().fill(0);
    if(b.size() == 0)
        return 0;

    z.resize(b.size());
    p.resize(b.size());
    r.resize(b.size());
    Ap.resize(b.size());
    reduction_result.resize_discard(1);

    const SizeT budget = static_cast<SizeT>(m_config.max_iter_ratio * b.size());
    return pcg(x, b, std::max<SizeT>(1, budget));
}

SizeT PCGSolver::pcg(cudatool::DenseVectorView<Float>  x,
                     cudatool::CDenseVectorView<Float> b,
                     SizeT                             max_iter)
{
    // Reuse an inactive vector for the partial sums of each dot product.
    auto dot = [this](DeviceDenseVector&       scratch,
                      const DeviceDenseVector& lhs,
                      const DeviceDenseVector& rhs)
    {
        return My_PCG_General_v_v_Reduction_Algorithm(
            scratch.data(), lhs.data(), rhs.data(), reduction_result.data(), r.size());
    };

    r.buffer_view().copy_from(b.buffer_view());
    apply_preconditioner(z, r);
    Float rz = dot(p, r, z);
    if(!std::isfinite(rz) || rz < 0)
        throw std::runtime_error("PCG invalid initial r^T z");
    if(rz == 0)
    {
        if(dot(p, r, r) != 0)
            throw std::runtime_error("PCG zero initial r^T z for nonzero residual");
        return 0;
    }

    const Float tolerance = m_config.global_tol_rate * rz;
    p.copy_from(z);
    SizeT completed = 0;
    while(completed < max_iter)
    {
        spmv(p.cview(), Ap.view());
        const Float pAp = dot(z, p, Ap);
        if(!std::isfinite(pAp) || pAp <= 0)
            throw std::runtime_error("PCG invalid p^T A p at iteration "
                                     + std::to_string(completed + 1));

        const Float alpha = rz / pAp;
        if(!std::isfinite(alpha))
            throw std::runtime_error("PCG non-finite step length");

        LaunchCudaKernal_default(z.size(),
                                 256,
                                 0,
                                 update_vector_dx_r,
                                 x.data(),
                                 r.data(),
                                 p.data(),
                                 Ap.data(),
                                 alpha,
                                 static_cast<int>(z.size()));
        ++completed;

        // Test the residual of the iterate we will actually return.
        apply_preconditioner(z, r);
        const Float rz_new = dot(Ap, r, z);
        if(!std::isfinite(rz_new) || rz_new < 0)
            throw std::runtime_error("PCG invalid r^T z at iteration "
                                     + std::to_string(completed));
        if(rz_new <= tolerance || completed == max_iter)
            break;

        const Float beta = rz_new / rz;
        if(!std::isfinite(beta))
            throw std::runtime_error("PCG non-finite direction coefficient");

        LaunchCudaKernal_default(z.size(),
                                 256,
                                 0,
                                 update_vector_c,
                                 p.data(),
                                 z.data(),
                                 beta,
                                 static_cast<int>(z.size()));
        rz = rz_new;
    }

    return completed;
}

}  // namespace gipc
