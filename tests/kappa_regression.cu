#include <core/GIPC.cuh>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const char* message)
{
    if(!condition)
        throw std::runtime_error(message);
}

void check_adaptive_kappa()
{
    device_TetraData mesh;
    GIPC             ipc;
    ipc.vertexNum = ipc.surf_vertexNum = 5;
    ipc.MALLOC_DEVICE_MEM();
    ipc._groundNormal.copy_from(std::vector<double3>{{0, 1, 0}});
    ipc._groundOffset.copy_from(std::vector<double>{0});
    ipc._environment_collisionPair.copy_from(std::vector<uint32_t>{4});

    ipc.bboxDiagSize2 = 1;
    ipc.dHat          = 1e-6;
    ipc.dTol          = 1e-18;
    ipc.meanMass      = 1;
    ipc.minKappaCoef  = 1e11;
    double base;
    ipc.suggestKappa(base);
    require(std::isfinite(base) && base > 0, "Invalid initial stiffness");

    // A point above a triangle, plus a separate ground vertex. The previous
    // closest primitive must survive a change in the current DCD list.
    const int4 pt = make_int4(-1, 1, 2, 3);
    const int4 far_pair = make_int4(-2, 2, -1, -1);
    auto move = [&](double height)
    {
        mesh.vertexes.copy_from(std::vector<double3>{
            {0, 1, height}, {-1, 0, 0}, {1, 0, 0}, {0, 2, 0}, {3, height, 0}});
        ipc._vertexes = mesh.vertexes.data();
    };
    auto accept = [&](double height)
    {
        move(height);
        ipc.postLineSearch(mesh, 1.0);
    };

    for(int mask : {1, 2, 3})
    {
        const unsigned ground = mask & 1;
        const unsigned self   = (mask >> 1) & 1;
        ipc.Kappa             = base;
        ipc.h_gpNum           = ground;
        ipc.h_cpNum[0]        = self;
        ipc._collisonPairs.copy_from(std::vector<int4>{pt});
        move(8e-10);
        ipc.captureCloseConstraints();
        require(ipc.h_close_gpNum == ground && ipc.h_close_cpNum == self,
                "Wrong initial close counts");
        accept(4e-10);
        require(ipc.Kappa == 2 * base, "First approach must double kappa once");
        accept(4e-10);
        accept(6e-10);
        require(ipc.Kappa == 2 * base, "Unchanged or increasing gap raised kappa");

        ipc._collisonPairs.copy_from(std::vector<int4>{far_pair, pt});
        ipc.h_cpNum[0] = self ? 2 : 0;
        accept(5e-10);
        require(ipc.Kappa == 4 * base && ipc.h_close_cpNum == self,
                "Reordered contact list corrupted previous distances");
        accept(2e-9);
        require(!ipc.h_close_gpNum && !ipc.h_close_cpNum, "Distant contact retained");
        accept(8e-10);
        require(ipc.Kappa == 4 * base, "Newly close contact has no history yet");

        ipc.Kappa = 75 * base;
        ipc.h_gpNum = ipc.h_cpNum[0] = 0;
        accept(4e-10);
        require(std::abs(ipc.Kappa / base - 100) < 1e-10, "Kappa cap or old IDs lost");
        require(!ipc.h_close_gpNum && !ipc.h_close_cpNum, "Empty list retained contacts");
        ipc.Kappa = base;
        accept(2e-10);
        require(ipc.Kappa == base, "Stale constraints after empty list");

        ipc.h_gpNum = ground;
        ipc.h_cpNum[0] = self;
        ipc._collisonPairs.copy_from(std::vector<int4>{pt});
        ipc.captureCloseConstraints();
        ipc.clearCloseConstraints();
        accept(1e-10);
        require(ipc.Kappa == base, "Stale constraints across substeps");
        ipc.clearCloseConstraints();
    }
}
}  // namespace

int run_kappa_regression()
{
    try
    {
        check_adaptive_kappa();
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "Adaptive kappa regression failed: " << e.what() << '\n';
        return 1;
    }
}
