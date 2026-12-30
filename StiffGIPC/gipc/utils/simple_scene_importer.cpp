#include <gipc/utils/simple_scene_importer.h>
#include <fstream>
#include <iostream>
#include <Eigen/Geometry>
#include <fem/fem_parameters.h>
#include <metis_sort.h>

namespace gipc
{
template <typename T, int dim, int max_dim = dim>
void from_json(const nlohmann::json&                                  json,
               Eigen::Matrix<T, dim, 1, Eigen::ColMajor, max_dim, 1>& vector)
{
    typedef Eigen::Matrix<T, dim, 1, Eigen::ColMajor, max_dim, 1> Vector;
    std::vector<T> list = json.get<std::vector<T>>();
    vector              = Eigen::Map<Vector>(list.data(), long(list.size()));
}

Eigen::Vector3d read_angular_field(const nlohmann::json& field)
{
    int angular_dim = 3;

    Eigen::Vector3d v;
    if(field.is_number())
    {
        v.setZero();
        v[0] = field.get<double>();
    }
    else
    {
        assert(field.is_array());
        from_json(field, v);
    }

    // Convert to radians for easy use later
    v *= FEM::PI / 180.0;

    return v;
}

SimpleSceneImporter::SimpleSceneImporter(std::string_view scene_file_name,
                                         std::string_view mesh_dir)
    : mesh_dir{mesh_dir}
{
    scene_json = json::parse(std::ifstream(std::string{scene_file_name}));
}

void SimpleSceneImporter::load_abd(tetrahedra_obj&        tetras,
                                   const std::string&     path,
                                   const Eigen::Matrix4d& transform,
                                   double                 young_modulus,
                                   BodyBoundaryType       boundary)
{
    tetras.load_tetrahedraMesh(path, transform, young_modulus, BodyType::ABD, boundary);
}

namespace
{
template <typename ReadMesh>
VertexRange load_deformable(tetrahedra_obj&    tetras,
                            const std::string& path,
                            int                dimension,
                            int                preconditioner_type,
                            ReadMesh           read_mesh)
{
    const int offset = tetras.vertexNum;
    if(preconditioner_type)
    {
        const auto paths = metis_sort(path, dimension);
        read_mesh(paths[0]);
        tetras.load_parts(paths[1]);
    }
    else
    {
        read_mesh(path);
    }
    return {offset, tetras.vertexNum - offset};
}
}  // namespace

VertexRange SimpleSceneImporter::load_fem(tetrahedra_obj&        tetras,
                                          const std::string&     path,
                                          const Eigen::Matrix4d& transform,
                                          double                 young_modulus,
                                          int                    preconditioner_type)
{
    return load_deformable(tetras, path, 3, preconditioner_type,
                           [&](const std::string& mesh)
    {
        tetras.load_tetrahedraMesh(mesh, transform, young_modulus, BodyType::FEM);
    });
}

VertexRange SimpleSceneImporter::load_cloth(tetrahedra_obj&        tetras,
                                            const std::string&     path,
                                            const Eigen::Matrix4d& transform,
                                            int                    preconditioner_type)
{
    return load_deformable(tetras, path, 2, preconditioner_type,
                           [&](const std::string& mesh)
    {
        tetras.load_triMesh(mesh, transform, 0);
    });
}


void SimpleSceneImporter::import_scene(tetrahedra_obj& tetras)
{
    const auto& rigid_bodies = scene_json["rigid_body_problem"]["rigid_bodies"];
    for(auto& rigid_body : rigid_bodies)
    {
        const auto& mesh = rigid_body["mesh"];

        Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
        Eigen::Matrix3d R         = Eigen::Matrix3d::Identity();

        auto T = Eigen::Transform<double, 4, Eigen::Affine>::Identity();

        if(rigid_body.find("rotation") != rigid_body.end())
        {
            Eigen::Vector3d rotation = read_angular_field(rigid_body["rotation"]);
            R = (Eigen::AngleAxisd(rotation.z(), Eigen::Vector3d::UnitZ())
                 * Eigen::AngleAxisd(rotation.y(), Eigen::Vector3d::UnitY())
                 * Eigen::AngleAxisd(rotation.x(), Eigen::Vector3d::UnitX()))
                    .toRotationMatrix();
        }

        Eigen::Vector3d translation;
        from_json(rigid_body["position"], translation);
        translation -= Eigen::Vector3d(11., 0., 30.);
        transform.block<3, 3>(0, 0) = R;
        transform.block<3, 1>(0, 3) = translation;
        //transform *= Eigen::Vector4d{0.1, 0.1, 0.1, 1.0}.asDiagonal();

        auto is_fixed = rigid_body["is_dof_fixed"].get<bool>();

        auto mesh_file = mesh_dir + std::string{mesh};
        auto boundary_type = is_fixed ? BodyBoundaryType::Fixed : BodyBoundaryType::Free;
        load_abd(tetras, mesh_file, transform, 1e7, boundary_type);
    }
}

}  // namespace gipc
