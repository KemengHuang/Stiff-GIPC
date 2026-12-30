#include <linear_system/solver/pcg_solver.h>
#include <gipc/utils/timer.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using gipc::Float;
using gipc::SizeT;

class TestSolver : public gipc::PCGSolver
{
  public:
    using PCGSolver::PCGSolver;
    using PCGSolver::solve;
};

struct Diagonal
{
    Float first;
    Float step;

    __host__ __device__ Float operator()(int i) const { return first + step * i; }
};

Diagonal matrix;
SizeT    spmv_calls;

__global__ void multiply(
    Diagonal d, Float a, const Float* x, Float b, Float* y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
        y[i] = a * d(i) * x[i] + (b == 0 ? 0 : b * y[i]);
}
}  // namespace

// Link these two test operators in place of i_linear_system_solver.cu.
// The iteration, reductions and vector updates all use pcg_solver.cu.
namespace gipc
{
IterativeSolver::~IterativeSolver() = default;

void IterativeSolver::spmv(Float                              a,
                           cudatool::CDenseVectorView<Float> x,
                           Float                              b,
                           cudatool::DenseVectorView<Float>  y)
{
    ++spmv_calls;
    multiply<<<(x.size() + 127) / 128, 128>>>(
        matrix, a, x.data(), b, y.data(), x.size());
    checkCudaErrors(cudaGetLastError());
}

void IterativeSolver::apply_preconditioner(cudatool::DenseVectorView<Float>  z,
                                           cudatool::CDenseVectorView<Float> r) const
{
    z.copy_from(r.buffer_view());
}
}  // namespace gipc

namespace
{
enum class Outcome
{
    Converged,
    Limit,
    Breakdown
};

bool run(const char*               name,
         Diagonal                  diagonal,
         const std::vector<Float>& rhs,
         SizeT                     expected_spmv,
         Outcome                   expected = Outcome::Converged,
         gipc::PCGSolverConfig     config   = {})
{
    matrix     = diagonal;
    spmv_calls = 0;
    TestSolver                          solver(config);
    cudatool::DeviceDenseVector<Float> x(rhs.size()), b;
    b.copy_from(rhs);
    x.fill(42);  // An immediate return must still initialize the solution.

    SizeT iterations = 0;
    bool  breakdown  = false;
    try
    {
        iterations = solver.solve(x.view(), b.cview());
    }
    catch(const std::runtime_error& error)
    {
        if(std::string(error.what()).find("PCG") == std::string::npos)
            throw;
        breakdown = true;
        std::cout << name << " raised " << error.what() << '\n';
    }

    std::vector<Float> result;
    x.copy_to(result);
    bool ok = spmv_calls == expected_spmv
              && breakdown == (expected == Outcome::Breakdown);
    Float rr = 0, bb = 0;
    for(int i = 0; i < static_cast<int>(rhs.size()); ++i)
    {
        ok = ok && std::isfinite(result[i]);
        if(breakdown)
        {
            ok = ok && result[i] == 0;  // Reject invalid input before updating x.
            continue;
        }
        Float residual = rhs[i] - matrix(i) * result[i];
        rr += residual * residual;
        bb += rhs[i] * rhs[i];
    }
    if(!breakdown)
    {
        // With the identity preconditioner, recompute r^T z on the host.
        bool converged = rr <= config.global_tol_rate * bb;
        ok = ok && iterations == spmv_calls && std::isfinite(rr)
             && converged == (expected == Outcome::Converged);
    }
    std::cout << (ok ? "PASS " : "FAIL ") << name << " spmv=" << spmv_calls
              << " expected=" << expected_spmv << " iterations=" << iterations
              << " x[0]=" << result.front() << " residual_squared=" << rr << '\n';
    return ok;
}
}  // namespace

int main()
{
    gipc::Timer::disable_all();
    const Float        nan = std::numeric_limits<Float>::quiet_NaN();
    std::vector<Float> rhs(12, 0);
    int failures = 0;
    failures += !run("zero_rhs", {1, 0}, rhs, 0);
    rhs[0] = 1e-12;
    failures += !run("small_positive_curvature", {1, 0}, rhs, 1);
    rhs[0] = 1;
    failures += !run("exact_identity", {1, 0}, rhs, 1);
    failures += !run("small_system", {1, 0}, {1, 0, 0}, 1);
    failures += !run("zero_curvature", {0, 0}, rhs, 1, Outcome::Breakdown);
    failures += !run("negative_curvature", {-1, 0}, rhs, 1, Outcome::Breakdown);
    failures += !run("nan_curvature", {nan, 0}, rhs, 1, Outcome::Breakdown);
    rhs[1] = 1;
    // The first step yields rr/bb = (0.01/2.01)^2, below 1e-4 but above 1e-8.
    failures += !run("near_identity", {1, 0.01}, rhs, 1);
    failures += !run("two_steps", {1, 1}, rhs, 2);
    rhs[0] = nan;
    failures += !run("nan_rhs", {1, 0}, rhs, 0, Outcome::Breakdown);

    gipc::PCGSolverConfig strict;
    strict.max_iter_ratio  = 0.25;
    strict.global_tol_rate = 1e-20;
    failures += !run("iteration_limit", {1, 1}, std::vector<Float>(12, 1),
                     3, Outcome::Limit, strict);
    return failures ? 1 : 0;
}
