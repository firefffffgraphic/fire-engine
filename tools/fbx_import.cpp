// FBX -> GMesh v4 converter.
// Usage: fbx_import input.fbx output.gmesh
//
// Supports static polygon meshes, node transforms, normals, tangents,
// material submeshes, and the first two FBX UV sets (UV0 + UV1).
// Skinning, blend shapes, animation, cameras, lights and material extraction
// are intentionally outside this converter's scope.

#include <ufbx.h>
#include <meshoptimizer.h>
#include "gmesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct Vec3 {
    float x, y, z;
};

struct CornerVertex {
    Vec3 position;
    Vec3 normal;
    float uv0[2];
    float uv1[2];
    float tangent[4];
};

static_assert(sizeof(unsigned int) == sizeof(uint32_t),
              "meshoptimizer index size mismatch");

static Vec3 sub(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

static Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

static float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static Vec3 normalize(Vec3 v) {
    const float len2 = dot(v, v);
    if (!std::isfinite(len2) || len2 <= 1e-20f)
        return {0.0f, 0.0f, 1.0f};

    const float invLen = 1.0f / std::sqrt(len2);
    return {v.x * invLen, v.y * invLen, v.z * invLen};
}

static uint32_t pack1010102(float x, float y, float z, float w) {
    auto quantize = [](float value, int bits) -> uint32_t {
        if (!std::isfinite(value))
            value = 0.0f;
        value = std::clamp(value, -1.0f, 1.0f);
        const float unorm = value * 0.5f + 0.5f;
        return static_cast<uint32_t>(meshopt_quantizeUnorm(unorm, bits));
    };

    return quantize(x, 10) |
           (quantize(y, 10) << 10) |
           (quantize(z, 10) << 20) |
           (quantize(w, 2) << 30);
}

static bool fail(const char* message) {
    std::fprintf(stderr, "error: %s\n", message);
    return false;
}

static bool fail(const std::string& message) {
    return fail(message.c_str());
}

static bool getMeshUV(
    const ufbx_mesh* mesh,
    uint32_t set,
    uint32_t index,
    float& u,
    float& v)
{
    ufbx_vec2 uv = { 0.0, 0.0 };

    if (set < mesh->uv_sets.count &&
        mesh->uv_sets.data[set].vertex_uv.exists) {
        uv = ufbx_get_vertex_vec2(
            &mesh->uv_sets.data[set].vertex_uv, index);
    } else if (set == 0 && mesh->vertex_uv.exists) {
        uv = ufbx_get_vertex_vec2(&mesh->vertex_uv, index);
    } else {
        return false;
    }

    u = static_cast<float>(uv.x);
    v = static_cast<float>(uv.y);
    return std::isfinite(u) && std::isfinite(v);
}

static bool importFBX(const char* inputPath, const char* outputPath) {
    ufbx_load_opts loadOpts{};
    loadOpts.generate_missing_normals = true;

    ufbx_error error{};
    ufbx_scene* scene = ufbx_load_file(inputPath, &loadOpts, &error);
    if (!scene) {
        std::string message = "ufbx failed to load FBX";
        if (error.description.data && error.description.length != 0) {
            message += ": ";
            message.append(error.description.data, error.description.length);
        }
        return fail(message);
    }

    std::vector<float> positions;
    std::vector<gmesh::Attribute> attributes;
    gmesh::UVSetArray uvSets;
    std::vector<gmesh::MeshInput> meshInputs;
    std::vector<gmesh::SubmeshInput> submeshInputs;

    size_t totalTriangleCount = 0;
    size_t importedMeshCount = 0;

    for (size_t nodeIndex = 0; nodeIndex < scene->nodes.count; ++nodeIndex) {
        const ufbx_node* node = scene->nodes.data[nodeIndex];
        const ufbx_mesh* mesh = node->mesh;
        if (!mesh || mesh->faces.count == 0)
            continue;

        if (!mesh->vertex_position.exists) {
            ufbx_free_scene(scene);
            return fail("FBX mesh has no position attribute");
        }

        const bool hasUV0 =
            (mesh->uv_sets.count > 0 && mesh->uv_sets.data[0].vertex_uv.exists) ||
            mesh->vertex_uv.exists;
        const bool hasUV1 =
            mesh->uv_sets.count > 1 && mesh->uv_sets.data[1].vertex_uv.exists;
        const uint32_t uvMask = gmesh::kUV0Mask | (hasUV1 ? 2u : 0u);

        // ufbx exposes polygon-corner attributes. Build a triangle-corner
        // stream first so UV/normal seams are preserved during deduplication.
        std::vector<CornerVertex> corners;
        std::vector<std::pair<uint32_t, size_t>> materialRanges;
        std::vector<uint32_t> triangulated;
        triangulated.resize(mesh->max_face_triangles * 3u);

        const ufbx_matrix normalMatrix =
            ufbx_matrix_for_normals(&node->geometry_to_world);
        const bool reverseWinding =
            (ufbx_matrix_determinant(&node->geometry_to_world) < 0.0) ^
            mesh->reversed_winding;

        for (size_t partIndex = 0;
             partIndex < mesh->material_parts.count;
             ++partIndex) {
            const ufbx_mesh_part& part = mesh->material_parts.data[partIndex];
            const size_t rangeStart = corners.size();

            for (uint32_t faceIndex : part.face_indices) {
                if (faceIndex >= mesh->faces.count) {
                    ufbx_free_scene(scene);
                    return fail("FBX material part contains an invalid face index");
                }

                const ufbx_face face = mesh->faces.data[faceIndex];
                if (face.num_indices < 3)
                    continue;

                const uint32_t numTriangles = ufbx_triangulate_face(
                    triangulated.data(), triangulated.size(), mesh, face);
                if (numTriangles == 0)
                    continue;

                for (uint32_t tri = 0; tri < numTriangles; ++tri) {
                    uint32_t triIndices[3] = {
                        triangulated[size_t(tri) * 3u + 0u],
                        triangulated[size_t(tri) * 3u + 1u],
                        triangulated[size_t(tri) * 3u + 2u]
                    };

                    if (reverseWinding)
                        std::swap(triIndices[1], triIndices[2]);

                    for (uint32_t cornerIndex : triIndices) {
                        CornerVertex vertex{};

                        const ufbx_vec3 sourcePosition =
                            ufbx_get_vertex_vec3(&mesh->vertex_position, cornerIndex);
                        const ufbx_vec3 worldPosition =
                            ufbx_transform_position(&node->geometry_to_world,
                                                    sourcePosition);

                        vertex.position = {
                            static_cast<float>(worldPosition.x),
                            static_cast<float>(worldPosition.y),
                            static_cast<float>(worldPosition.z)
                        };

                        if (mesh->vertex_normal.exists) {
                            const ufbx_vec3 sourceNormal =
                                ufbx_get_vertex_vec3(&mesh->vertex_normal, cornerIndex);
                            const ufbx_vec3 worldNormal =
                                ufbx_transform_direction(&normalMatrix, sourceNormal);
                            vertex.normal = normalize({
                                static_cast<float>(worldNormal.x),
                                static_cast<float>(worldNormal.y),
                                static_cast<float>(worldNormal.z)
                            });
                        } else {
                            vertex.normal = {0.0f, 0.0f, 1.0f};
                        }

                        if (!finite(vertex.position) || !finite(vertex.normal)) {
                            ufbx_free_scene(scene);
                            return fail("FBX contains a non-finite position or normal");
                        }

                        if (hasUV0 && !getMeshUV(
                                mesh, 0, cornerIndex,
                                vertex.uv0[0], vertex.uv0[1])) {
                            ufbx_free_scene(scene);
                            return fail("FBX contains an invalid UV0 value");
                        }

                        if (hasUV1) {
                            if (!getMeshUV(mesh, 1, cornerIndex,
                                           vertex.uv1[0], vertex.uv1[1])) {
                                ufbx_free_scene(scene);
                                return fail("FBX contains an invalid UV1 value");
                            }
                        } else {
                            vertex.uv1[0] = vertex.uv0[0];
                            vertex.uv1[1] = vertex.uv0[1];
                        }

                        // Match the runtime convention used by the existing
                        // OBJ converter: flip V in both channels.
                        vertex.uv0[1] = 1.0f - vertex.uv0[1];
                        vertex.uv1[1] = 1.0f - vertex.uv1[1];
                        corners.push_back(vertex);
                    }
                }
            }

            const size_t rangeCount = corners.size() - rangeStart;
            if (rangeCount != 0) {
                const uint32_t material = node->materials.count != 0
                    ? part.index
                    : gmesh::kInvalidIndex;
                materialRanges.push_back({material, rangeCount});
            }
        }

        if (corners.empty())
            continue;
        if (corners.size() % 3u != 0 ||
            corners.size() > std::numeric_limits<unsigned int>::max()) {
            ufbx_free_scene(scene);
            return fail("FBX mesh has too many triangle corners");
        }

        const size_t cornerCount = corners.size();
        std::vector<float> tangents(cornerCount * 4u, 0.0f);

        meshopt_generateTangents(
            tangents.data(), nullptr, cornerCount,
            &corners[0].position.x, cornerCount, sizeof(CornerVertex),
            &corners[0].normal.x, sizeof(CornerVertex),
            &corners[0].uv0[0], sizeof(CornerVertex),
            meshopt_TangentCompatible);

        for (size_t i = 0; i < cornerCount; ++i) {
            std::memcpy(corners[i].tangent, &tangents[i * 4u],
                        sizeof(corners[i].tangent));

            for (float& component : corners[i].tangent) {
                if (!std::isfinite(component))
                    component = 0.0f;
            }

            Vec3 tangent{
                corners[i].tangent[0],
                corners[i].tangent[1],
                corners[i].tangent[2]
            };
            const Vec3 normal = corners[i].normal;
            tangent = sub(tangent, Vec3{
                normal.x * dot(normal, tangent),
                normal.y * dot(normal, tangent),
                normal.z * dot(normal, tangent)
            });

            if (dot(tangent, tangent) <= 1e-20f) {
                const Vec3 axis = std::fabs(normal.z) < 0.999f
                    ? Vec3{0.0f, 0.0f, 1.0f}
                    : Vec3{0.0f, 1.0f, 0.0f};
                tangent = normalize(cross(axis, normal));
            } else {
                tangent = normalize(tangent);
            }

            corners[i].tangent[0] = tangent.x;
            corners[i].tangent[1] = tangent.y;
            corners[i].tangent[2] = tangent.z;
            corners[i].tangent[3] = corners[i].tangent[3] < 0.0f
                ? 1.0f : -1.0f;
        }

        // Deduplicate using the entire vertex, including both UV channels.
        std::vector<unsigned int> remap(cornerCount);
        std::vector<unsigned int> indices(cornerCount);
        const size_t uniqueCount = meshopt_generateVertexRemap(
            remap.data(), nullptr, cornerCount,
            corners.data(), cornerCount, sizeof(CornerVertex));

        if (uniqueCount == 0 ||
            uniqueCount > std::numeric_limits<uint32_t>::max()) {
            ufbx_free_scene(scene);
            return fail("FBX vertex remapping produced an invalid vertex count");
        }

        std::vector<CornerVertex> vertices(uniqueCount);
        meshopt_remapIndexBuffer(indices.data(), nullptr, cornerCount, remap.data());
        meshopt_remapVertexBuffer(vertices.data(), corners.data(), cornerCount,
                                  sizeof(CornerVertex), remap.data());

        size_t indexOffset = 0;
        for (const auto& range : materialRanges) {
            const size_t rangeIndexCount = range.second;
            if (rangeIndexCount == 0 || rangeIndexCount % 3u != 0 ||
                indexOffset > indices.size() ||
                rangeIndexCount > indices.size() - indexOffset) {
                ufbx_free_scene(scene);
                return fail("FBX material ranges are invalid");
            }

            unsigned int* rangeIndices = indices.data() + indexOffset;
            meshopt_optimizeVertexCache(
                rangeIndices, rangeIndices, rangeIndexCount, uniqueCount);
            meshopt_optimizeOverdraw(
                rangeIndices, rangeIndices, rangeIndexCount,
                &vertices[0].position.x, uniqueCount,
                sizeof(CornerVertex), 1.05f);
            indexOffset += rangeIndexCount;
        }

        if (indexOffset != indices.size()) {
            ufbx_free_scene(scene);
            return fail("FBX material ranges do not cover the index buffer");
        }

        std::vector<CornerVertex> fetchedVertices(uniqueCount);
        const size_t fetchedCount = meshopt_optimizeVertexFetch(
            fetchedVertices.data(), indices.data(), indices.size(),
            vertices.data(), uniqueCount, sizeof(CornerVertex));

        if (fetchedCount == 0 || fetchedCount > uniqueCount) {
            ufbx_free_scene(scene);
            return fail("FBX vertex-fetch optimization returned an invalid count");
        }
        fetchedVertices.resize(fetchedCount);

        if (positions.size() / 3u > std::numeric_limits<uint32_t>::max() ||
            fetchedCount > std::numeric_limits<uint32_t>::max() - positions.size() / 3u) {
            ufbx_free_scene(scene);
            return fail("FBX scene exceeds GMesh vertex limits");
        }

        const uint32_t baseVertex = static_cast<uint32_t>(positions.size() / 3u);
        meshInputs.push_back({
            baseVertex,
            static_cast<uint32_t>(fetchedCount),
            uvMask
        });

        for (const CornerVertex& vertex : fetchedVertices) {
            positions.push_back(vertex.position.x);
            positions.push_back(vertex.position.y);
            positions.push_back(vertex.position.z);

            attributes.push_back({
                pack1010102(vertex.normal.x, vertex.normal.y, vertex.normal.z, -1.0f),
                pack1010102(vertex.tangent[0], vertex.tangent[1],
                            vertex.tangent[2], vertex.tangent[3]),
                meshopt_quantizeHalf(vertex.uv0[0]),
                meshopt_quantizeHalf(vertex.uv0[1])
            });

            uvSets[0].push_back({
                meshopt_quantizeHalf(vertex.uv0[0]),
                meshopt_quantizeHalf(vertex.uv0[1])
            });
            uvSets[1].push_back({
                meshopt_quantizeHalf(vertex.uv1[0]),
                meshopt_quantizeHalf(vertex.uv1[1])
            });
        }

        indexOffset = 0;
        for (const auto& range : materialRanges) {
            gmesh::SubmeshInput submesh{};
            submesh.meshIndex = static_cast<uint32_t>(meshInputs.size() - 1u);
            submesh.material = range.first;
            submesh.indices.assign(
                indices.begin() + static_cast<std::ptrdiff_t>(indexOffset),
                indices.begin() + static_cast<std::ptrdiff_t>(indexOffset + range.second));
            submeshInputs.push_back(std::move(submesh));
            indexOffset += range.second;
        }

        totalTriangleCount += indices.size() / 3u;
        ++importedMeshCount;
    }

    ufbx_free_scene(scene);

    if (meshInputs.empty())
        return fail("FBX contains no importable polygon meshes");

    const std::vector<uint8_t> file = gmesh::write(
        positions, attributes, uvSets, meshInputs, submeshInputs);
    if (file.empty())
        return fail("GMesh v4 writer rejected the imported FBX geometry");

    FILE* output = std::fopen(outputPath, "wb");
    if (!output)
        return fail("cannot open output GMesh file");

    const size_t written = std::fwrite(file.data(), 1, file.size(), output);
    const bool closeSucceeded = std::fclose(output) == 0;
    if (written != file.size() || !closeSucceeded)
        return fail("failed to write complete GMesh file");

    std::printf(
        "Imported %zu mesh nodes, %zu triangles, %zu vertices, "
        "%zu submeshes, %zu bytes\n",
        importedMeshCount, totalTriangleCount, attributes.size(),
        submeshInputs.size(), file.size());

    return true;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr,
            "usage: fbx_import input.fbx output.gmesh\n");
        return 1;
    }

    return importFBX(argv[1], argv[2]) ? 0 : 1;
}
