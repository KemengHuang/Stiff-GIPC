#include <gipc/utils/simple_scene_importer.h>
#include <iostream>
#include <stdexcept>

namespace
{
void require(bool ok, const char* message)
{
    if(!ok)
        throw std::runtime_error(message);
}

void check_scene(int preconditioner)
{
    gipc::SimpleSceneImporter importer;
    tetrahedra_obj            mesh;
    Eigen::Matrix4d           transform = Eigen::Matrix4d::Identity();
    const std::string         cube = GIPC_ASSETS_DIR "tetMesh/cube.msh";
    const std::string         cloth = GIPC_ASSETS_DIR "triMesh/cloth_high.obj";

    importer.load_abd(mesh, cube, transform, 1e5, BodyBoundaryType::Fixed);
    const int abd_end = mesh.vertexNum;
    transform(0, 3) = 2;
    auto solid = importer.load_fem(mesh, cube, transform, 1e4, preconditioner);
    require(mesh.body_id_to_is_fixed.at(0) == BodyBoundaryType::Fixed,
            "ABD body lost its fixed boundary");
    require(solid.begin() == abd_end && solid.count == 8,
            "FEM vertex range does not follow the ABD prefix");

    transform(0, 3) = 4;
    auto first = importer.load_cloth(mesh, cloth, transform, preconditioner);
    const auto edges = mesh.tri_edges.size();
    require(edges > 0 && first.begin() == solid.end(), "Invalid first cloth");
    transform(0, 3) = 8;
    auto second = importer.load_cloth(mesh, cloth, transform, preconditioner);
    require(second.begin() == first.end() && second.end() == mesh.vertexNum
                && first.count == second.count, "Invalid second cloth");
    require(mesh.tri_edges.size() == 2 * edges
                && mesh.tri_edges_adj_points.size() == 2 * edges,
            "Loading another cloth duplicated bending edges");
    for(size_t i = 0; i < 2 * edges; ++i)
    {
        const auto range = i < edges ? first : second;
        const auto edge = mesh.tri_edges[i];
        const auto adj = mesh.tri_edges_adj_points[i];
        for(auto v : {edge.x, edge.y, adj.x, adj.y})
            require(v >= static_cast<unsigned>(range.begin())
                        && v < static_cast<unsigned>(range.end()),
                    "Bending stencil refers to a different mesh");
    }

    // Ranges must remain valid after later imports have grown the vectors.
    const auto all = [](const double3&) { return true; };
    const auto right = [](const double3& v) { return v.x > 2; };
    require(mesh.fix_vertices(solid, right) == 4 && mesh.fix_vertices(solid, right) == 0,
            "Fixing vertices must count only newly fixed points");
    require(mesh.fix_vertices(second, all) == second.count, "Incomplete cloth selection");
    for(int i = 0; i < mesh.vertexNum; ++i)
    {
        bool expected = (i >= solid.begin() && i < solid.end() && mesh.vertexes[i].x > 2)
                        || i >= second.begin();
        require(mesh.boundaryTypies.at(i) == static_cast<int>(expected),
                "Vertex selection escaped its mesh or used the wrong coordinates");
    }

    mesh.boundaryTypies[first.begin()] = 2;
    require(mesh.fix_vertices({first.begin(), 1}, all) == 0
                && mesh.boundaryTypies[first.begin()] == 2,
            "Existing boundary was overwritten");
    const auto saved = mesh.boundaryTypies;
    for(auto invalid : {gipc::VertexRange{0, abd_end},
                        gipc::VertexRange{-1, 1},
                        gipc::VertexRange{solid.begin(), -1},
                        gipc::VertexRange{mesh.vertexNum, 1}})
    {
        bool rejected = false;
        try
        {
            mesh.fix_vertices(invalid, all);
        }
        catch(const std::out_of_range&)
        {
            rejected = true;
        }
        require(rejected && saved == mesh.boundaryTypies, "Invalid vertex range accepted");
    }
}
}  // namespace

struct LegacyMeshTestAccess
{
    static void check()
    {
        using gipc::BodyType;
        const std::string cube = GIPC_ASSETS_DIR "tetMesh/cube.msh";
        const std::string ipc  = GIPC_TEST_DATA_DIR "single_tet.msh";
        const auto offset = make_double3(3, -5, 7);
        Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
        t.topLeftCorner<3, 3>() *= 2;
        t.topRightCorner<3, 1>() << -3, 5, -7;
        tetrahedra_obj mesh;
        mesh.load_tetrahedraMesh(cube, t, BodyType::ABD, BodyBoundaryType::Fixed);
        mesh.load_tetrahedraMesh(cube, t, 2.5e4, BodyType::FEM);
        mesh.load_tetrahedraMesh(cube, t, BodyType::FEM);
        mesh.load_tetrahedraMesh(cube, 2, offset, BodyType::FEM);
        const int fixed_begin = mesh.vertexNum;
        mesh.load_tetrahedraMesh_IPC_TetMesh(ipc, 2, offset, true);
        mesh.load_tetrahedraMesh_IPC_TetMesh(ipc, 2, offset, false);

        // Four cubes (8 points, 5 tets each), then two unnumbered IPC tets.
        const auto& counts = mesh.abd_fem_count_info;
        require(mesh.vertexNum == 40 && mesh.tetrahedraNum == 22
                    && mesh.vertexOffset == 40 && mesh.abd_vertexOffset == 8
                    && mesh.abd_tetOffset == 5, "Legacy mesh offsets are incorrect");
        require(mesh.apply_gravity.size() == 40
                    && mesh.vert_youngth_modules.size() == 22,
                "Legacy meshes lack per-vertex gravity or per-tet material");
        require(counts.abd_body_num == 1 && counts.fem_body_num == 5
                    && counts.fem_point_offset == 8 && counts.fem_point_num == 32
                    && counts.fem_tet_offset == 5 && counts.fem_tet_num == 17
                    && mesh.body_id_to_is_fixed.size() == 6
                    && mesh.body_id_to_is_fixed[0] == BodyBoundaryType::Fixed,
                "Legacy meshes corrupted body counts or the ABD boundary");
        for(int i = 0; i < mesh.vertexNum; ++i)
        {
            require(mesh.apply_gravity[i] == 1
                        && mesh.point_id_to_body_id.at(i) == (i < 8 ? 0 : -1),
                    "Legacy vertex gravity or body mapping is incorrect");
            const bool fixed = i >= fixed_begin && i < fixed_begin + 4;
            require(mesh.boundaryTypies.at(i) == static_cast<int>(fixed),
                    "IPC fixed boundary escaped its own vertex range");
        }
        for(int i = 0; i < mesh.tetrahedraNum; ++i)
        {
            const double expected = i < 5 ? 1e7 : (i < 10 ? 2.5e4 : 1e4);
            require(mesh.vert_youngth_modules[i] == expected
                        && mesh.tet_id_to_body_id.at(i) == (i < 5 ? 0 : -1),
                    "Legacy tet material or body mapping is incorrect");
        }
        for(int i = 8; i < fixed_begin; ++i)
        {
            const auto& a = mesh.vertexes.at(i % 8);
            const auto& b = mesh.vertexes.at(i);
            require(a.x == b.x && a.y == b.y && a.z == b.z,
                    "Scale/offset and matrix transforms disagree");
        }
        for(int i = 0; i < 2; ++i)
        {
            const unsigned base = fixed_begin + 4 * i;
            const auto& tet = mesh.tetrahedras.at(20 + i);
            require(tet.x == base && tet.y == base + 1
                        && tet.z == base + 2 && tet.w == base + 3,
                    "IPC tet indices were not rebased");
            const auto& p = mesh.vertexes.at(base + 1);
            require(p.x == -1 && p.y == 5 && p.z == -7,
                    "IPC coordinates must use scale * position - offset");
        }
    }
};

int main()
{
    try
    {
        check_scene(0);
        check_scene(1);
        LegacyMeshTestAccess::check();
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
