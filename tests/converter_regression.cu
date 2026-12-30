#include <linear_system/utils/converter.h>
#include <gipc/utils/timer.h>
#include <algorithm>
#include <iostream>
#include <vector>

int main()
{
    gipc::Timer::disable_all();
    GIPCTripletMatrix mat;
    mat.init_var();
    mat.reshape(2, 2);
    gipc::Converter converter;

    // Exercise a single element, partial warps and reuse of a larger workspace.
    for(int n : {1, 10, 33, 5123, 2})
    {
        // Rebuild each input without copying unused conversion workspace.
        mat.resize_triplets_discard(2 * n);
        mat.m_block_values.view().fill(Eigen::Matrix3d::Identity());
        std::vector<int> indices(n);
        for(int i = 0; i < n; ++i)
            indices[i] = i % 2;
        mat.m_block_row_indices.view().subview(0, n).copy_from(indices.data());
        mat.m_block_col_indices.view().subview(0, n).copy_from(indices.data());

        converter.convert(mat, 0, n, n);
        const int unique_count = std::min(n, 2);
        if(mat.h_unique_key_number != unique_count)
            return 1;
        for(int i = 0; i < unique_count; ++i)
        {
            Eigen::Matrix3d block;
            checkCudaErrors(cudaMemcpy(&block, mat.block_values(i),
                                       sizeof(block), cudaMemcpyDeviceToHost));
            const int count = i == 0 ? (n + 1) / 2 : n / 2;
            if(!block.isApprox(count * Eigen::Matrix3d::Identity()))
            {
                std::cerr << "Incorrect sum for " << n << " input blocks\n";
                return 1;
            }
        }
        uint32_t last;
        checkCudaErrors(cudaMemcpy(&last, mat.block_temp_buffer(n - 1),
                                   sizeof(last), cudaMemcpyDeviceToHost));
        if(last != 0)
        {
            std::cerr << "Missing final scan flag for " << n << " blocks\n";
            return 1;
        }
    }
    return 0;
}
