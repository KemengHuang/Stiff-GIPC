#pragma once
#include <io/load_mesh.h>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace gipc
{
class SimpleSceneImporter
{
    using json = nlohmann::json;

  public:
    SimpleSceneImporter() = default;
    SimpleSceneImporter(std::string_view scene_file_name,
                        std::string_view mesh_dir);
    json        scene_json;
    std::string mesh_dir;

    void import_scene(tetrahedra_obj& tetras);
    void load_abd(tetrahedra_obj&        tetras,
                  const std::string&     path,
                  const Eigen::Matrix4d& transform,
                  double                 young_modulus,
                  BodyBoundaryType       boundary = BodyBoundaryType::Free);

    // Returned indices follow any METIS reordering. Apply vertex constraints
    // to this range with tetrahedra_obj::fix_vertices before uploading.
    VertexRange load_fem(tetrahedra_obj&        tetras,
                         const std::string&     path,
                         const Eigen::Matrix4d& transform,
                         double                 young_modulus,
                         int                    preconditioner_type);
    VertexRange load_cloth(tetrahedra_obj&        tetras,
                           const std::string&     path,
                           const Eigen::Matrix4d& transform,
                           int                    preconditioner_type);
};

}  // namespace gipc
