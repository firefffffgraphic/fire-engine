// GMesh v4: GPU-ready static mesh format (little-endian, C++17).
//
// File layout:
//   [Header][Mesh table][Submesh table][padding][GPU data]
//
// GPU data (all offsets relative to dataStart):
//   [R16G16B16A16_UNORM positions][padding]
//   [packed normal/tangent attributes][padding]
//   [per-mesh UV streams, only for sets enabled in uvMask][padding]
//   [submesh index data, each block 16-byte aligned]
//
// UV offsets are relative to dataStart. UV streams contain one half2 per
// vertex in the owning Mesh. Submesh indices are relative to Mesh::baseVertex.
//
// The legacy write(positions, attrs, meshes, submeshes) overload remains
// available and writes Attribute::u/v as UV0.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace gmesh {

constexpr uint32_t kVersion = 4;
constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
constexpr uint32_t kUVSetCount = 2;
constexpr uint32_t kUV0Mask = 1u;

struct Position {
    uint16_t x, y, z, w; // R16G16B16A16_UNORM; w is reserved and written as 0.
};

struct Attribute {
    uint32_t normal;  // A2B10G10R10_UNORM_PACK32
    uint32_t tangent; // A2B10G10R10_UNORM_PACK32
    uint16_t u, v;    // Legacy UV0 storage; not consumed by the v3 vertex layout.
};

struct UV {
    uint16_t u, v; // R16G16_SFLOAT (IEEE-754 half floats)
};

struct Header {
    char magic[4];
    uint32_t version;
    uint32_t vertexCount;
    uint32_t meshCount;
    uint32_t submeshCount;
    uint32_t dataStart;          // file offset, 16-byte aligned
    uint32_t dataSize;           // byte count of the GPU data block
    uint32_t submeshTableOffset; // file offset; mesh table starts after Header
    uint32_t attrOffset;         // relative to dataStart
    uint32_t indexOffset;        // relative to dataStart; after all UV streams
    uint32_t reserved[6];
};

struct Mesh {
    float posMin[3];
    float posExtent[3];
    uint32_t baseVertex;
    uint32_t vertexCount;
    uint32_t uvMask;       // bit N means UV set N exists; UV0 is required
    uint32_t uvOffsets[kUVSetCount]; // relative to dataStart; zero when the set is absent
};

struct Submesh {
    uint32_t meshIndex;
    uint32_t indexOffset; // bytes relative to dataStart
    uint32_t indexCount;
    uint32_t indexSize;   // 2 or 4 bytes
    uint32_t material;
    uint32_t reserved;
};

static_assert(sizeof(Position) == 8, "Unexpected Position layout");
static_assert(sizeof(Attribute) == 12, "Unexpected Attribute layout");
static_assert(sizeof(UV) == 4, "Unexpected UV layout");
static_assert(sizeof(Header) == 64, "Unexpected Header layout");
static_assert(sizeof(Mesh) == 44, "Unexpected Mesh layout");
static_assert(sizeof(Submesh) == 24, "Unexpected Submesh layout");
static_assert(alignof(Header) <= 4 && alignof(Mesh) <= 4 &&
              alignof(Submesh) <= 4, "Unexpected file-structure alignment");

inline bool checkedAdd(uint64_t a, uint64_t b, uint64_t& result) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        return false;
    result = a + b;
    return true;
}

inline bool checkedMul(uint64_t a, uint64_t b, uint64_t& result) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        return false;
    result = a * b;
    return true;
}

inline bool align16Checked(uint64_t value, uint64_t& result) {
    uint64_t added = 0;
    if (!checkedAdd(value, 15u, added))
        return false;
    result = added & ~uint64_t(15u);
    return true;
}

inline uint64_t align16(uint64_t value) {
    uint64_t result = 0;
    return align16Checked(value, result) ? result : 0;
}

struct MeshInput {
    uint32_t baseVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t uvMask = kUV0Mask;
};

struct SubmeshInput {
    uint32_t meshIndex = 0;
    uint32_t material = 0;
    std::vector<uint32_t> indices; // relative to the owning mesh
};

using UVSetArray = std::array<std::vector<UV>, kUVSetCount>;

namespace detail {

inline bool validUVMask(uint32_t mask) {
    return (mask & ~((1u << kUVSetCount) - 1u)) == 0 &&
           (mask & kUV0Mask) != 0;
}

inline bool buildMeshBounds(const std::vector<float>& positions,
                            uint32_t vertexCount,
                            const std::vector<MeshInput>& inputs,
                            std::vector<Mesh>& meshes) {
    std::vector<uint8_t> assigned(vertexCount, uint8_t(0));
    meshes.clear();
    meshes.reserve(inputs.size());

    for (const MeshInput& input : inputs) {
        const uint64_t meshEnd =
            uint64_t(input.baseVertex) + uint64_t(input.vertexCount);

        if (input.vertexCount == 0 || meshEnd > vertexCount ||
            !validUVMask(input.uvMask))
            return false;

        Mesh mesh{};
        mesh.baseVertex = input.baseVertex;
        mesh.vertexCount = input.vertexCount;
        mesh.uvMask = input.uvMask;

        for (int axis = 0; axis < 3; ++axis) {
            float minValue = std::numeric_limits<float>::max();
            float maxValue = std::numeric_limits<float>::lowest();

            for (uint32_t i = 0; i < input.vertexCount; ++i) {
                const size_t component =
                    (size_t(input.baseVertex) + size_t(i)) * 3u + size_t(axis);
                const float value = positions[component];

                if (!std::isfinite(value))
                    return false;

                minValue = std::min(minValue, value);
                maxValue = std::max(maxValue, value);
            }

            const float extent = maxValue - minValue;
            if (!std::isfinite(extent) || extent < 0.0f)
                return false;

            mesh.posMin[axis] = minValue;
            mesh.posExtent[axis] = extent;
        }

        for (uint32_t i = 0; i < input.vertexCount; ++i) {
            const size_t vertex = size_t(input.baseVertex) + size_t(i);
            if (assigned[vertex] != 0)
                return false;
            assigned[vertex] = 1;
        }

        meshes.push_back(mesh);
    }

    for (uint8_t isAssigned : assigned) {
        if (isAssigned == 0)
            return false;
    }

    return true;
}

} // namespace detail

// v3 writer. Each UV set vector is indexed by global vertex index. If a set is
// used by any mesh, its vector must contain exactly vertexCount entries.
// Values are half-float bit patterns, not ordinary float values.
inline std::vector<uint8_t> write(
    const std::vector<float>& positions,
    const std::vector<Attribute>& attrs,
    const UVSetArray& uvSets,
    const std::vector<MeshInput>& meshInputs,
    const std::vector<SubmeshInput>& submeshInputs)
{
    const uint64_t vertexCount64 = static_cast<uint64_t>(attrs.size());
    uint64_t expectedPositionCount = 0;

    if (!checkedMul(vertexCount64, 3u, expectedPositionCount) ||
        expectedPositionCount != positions.size())
        return {};

    if (vertexCount64 == 0 ||
        vertexCount64 > std::numeric_limits<uint32_t>::max() ||
        meshInputs.empty() ||
        meshInputs.size() > std::numeric_limits<uint32_t>::max() ||
        submeshInputs.size() > std::numeric_limits<uint32_t>::max())
        return {};

    const uint32_t vertexCount = static_cast<uint32_t>(vertexCount64);

    std::vector<Mesh> meshes;
    if (!detail::buildMeshBounds(positions, vertexCount, meshInputs, meshes))
        return {};

    uint32_t usedUVMask = 0;
    for (const Mesh& mesh : meshes)
        usedUVMask |= mesh.uvMask;

    for (uint32_t set = 0; set < kUVSetCount; ++set) {
        if ((usedUVMask & (1u << set)) != 0 &&
            uvSets[set].size() != vertexCount)
            return {};
    }

    Header header{};
    std::memcpy(header.magic, "GMSH", 4);
    header.version = kVersion;
    header.vertexCount = vertexCount;
    header.meshCount = static_cast<uint32_t>(meshes.size());
    header.submeshCount = static_cast<uint32_t>(submeshInputs.size());

    uint64_t meshTableBytes = 0;
    uint64_t submeshTableOffset = 0;
    uint64_t submeshTableBytes = 0;
    uint64_t tableEnd = 0;
    uint64_t dataStart = 0;

    if (!checkedMul(meshes.size(), sizeof(Mesh), meshTableBytes) ||
        !checkedAdd(sizeof(Header), meshTableBytes, submeshTableOffset) ||
        !checkedMul(submeshInputs.size(), sizeof(Submesh), submeshTableBytes) ||
        !checkedAdd(submeshTableOffset, submeshTableBytes, tableEnd) ||
        !align16Checked(tableEnd, dataStart) ||
        submeshTableOffset > std::numeric_limits<uint32_t>::max() ||
        dataStart > std::numeric_limits<uint32_t>::max())
        return {};

    header.submeshTableOffset = static_cast<uint32_t>(submeshTableOffset);
    header.dataStart = static_cast<uint32_t>(dataStart);

    uint64_t positionBytes = 0;
    uint64_t attributeBytes = 0;
    uint64_t attrOffset = 0;
    uint64_t afterAttributes = 0;

    if (!checkedMul(vertexCount64, sizeof(Position), positionBytes) ||
        !checkedMul(vertexCount64, sizeof(Attribute), attributeBytes) ||
        !align16Checked(positionBytes, attrOffset) ||
        !checkedAdd(attrOffset, attributeBytes, afterAttributes) ||
        attrOffset > std::numeric_limits<uint32_t>::max())
        return {};

    header.attrOffset = static_cast<uint32_t>(attrOffset);

    // Allocate each present per-mesh UV stream as its own 16-byte-aligned block.
    uint64_t cursor = 0;
    if (!align16Checked(afterAttributes, cursor))
        return {};

    for (Mesh& mesh : meshes) {
        for (uint32_t set = 0; set < kUVSetCount; ++set) {
            if ((mesh.uvMask & (1u << set)) == 0) {
                mesh.uvOffsets[set] = 0;
                continue;
            }

            if (cursor > std::numeric_limits<uint32_t>::max())
                return {};

            mesh.uvOffsets[set] = static_cast<uint32_t>(cursor);

            uint64_t streamBytes = 0;
            uint64_t streamEnd = 0;
            if (!checkedMul(mesh.vertexCount, sizeof(UV), streamBytes) ||
                !checkedAdd(cursor, streamBytes, streamEnd) ||
                !align16Checked(streamEnd, cursor) ||
                cursor > std::numeric_limits<uint32_t>::max())
                return {};
        }
    }

    if (cursor > std::numeric_limits<uint32_t>::max())
        return {};
    header.indexOffset = static_cast<uint32_t>(cursor);

    std::vector<Submesh> submeshes;
    submeshes.reserve(submeshInputs.size());

    for (const SubmeshInput& input : submeshInputs) {
        if (input.meshIndex >= meshes.size() || input.indices.empty() ||
            input.indices.size() > std::numeric_limits<uint32_t>::max())
            return {};

        const Mesh& mesh = meshes[input.meshIndex];
        const uint32_t indexSize = mesh.vertexCount <= 65536u ? 2u : 4u;

        for (uint32_t index : input.indices) {
            if (index >= mesh.vertexCount)
                return {};
        }

        if (cursor > std::numeric_limits<uint32_t>::max())
            return {};

        submeshes.push_back({
            input.meshIndex,
            static_cast<uint32_t>(cursor),
            static_cast<uint32_t>(input.indices.size()),
            indexSize,
            input.material,
            0u
        });

        uint64_t indexBytes = 0;
        uint64_t nextCursor = 0;
        if (!checkedMul(input.indices.size(), indexSize, indexBytes) ||
            !checkedAdd(cursor, indexBytes, nextCursor) ||
            !align16Checked(nextCursor, cursor) ||
            cursor > std::numeric_limits<uint32_t>::max())
            return {};
    }

    header.dataSize = static_cast<uint32_t>(cursor);

    uint64_t fileSize = 0;
    if (!checkedAdd(dataStart, cursor, fileSize) ||
        fileSize > std::numeric_limits<uint32_t>::max() ||
        fileSize > std::numeric_limits<size_t>::max())
        return {};

    std::vector<uint8_t> file(static_cast<size_t>(fileSize), uint8_t(0));

    auto put = [&file](size_t offset, const void* source, size_t byteCount) {
        if (byteCount != 0)
            std::memcpy(file.data() + offset, source, byteCount);
    };

    put(0, &header, sizeof(header));
    put(sizeof(Header), meshes.data(), meshes.size() * sizeof(Mesh));
    put(static_cast<size_t>(header.submeshTableOffset),
        submeshes.data(), submeshes.size() * sizeof(Submesh));

    // Quantize positions using each mesh's independent bounds.
    for (const Mesh& mesh : meshes) {
        for (uint32_t i = 0; i < mesh.vertexCount; ++i) {
            const uint32_t vertex = mesh.baseVertex + i;
            uint16_t quantized[4] = {0, 0, 0, 0};

            for (int axis = 0; axis < 3; ++axis) {
                if (mesh.posExtent[axis] > 0.0f) {
                    const float position =
                        positions[size_t(vertex) * 3u + size_t(axis)];
                    const double normalized =
                        (double(position) - double(mesh.posMin[axis])) /
                        double(mesh.posExtent[axis]);
                    const double scaled =
                        std::clamp(normalized, 0.0, 1.0) * 65535.0;
                    quantized[axis] = static_cast<uint16_t>(scaled + 0.5);
                }
            }

            const size_t destination =
                size_t(header.dataStart) + size_t(vertex) * sizeof(Position);
            put(destination, quantized, sizeof(quantized));
        }
    }

    // Attribute::u/v are retained in the file for compatibility with tools,
    // but v3 rendering reads UVs from the dedicated streams below.
    put(size_t(header.dataStart) + header.attrOffset,
        attrs.data(), attrs.size() * sizeof(Attribute));

    for (const Mesh& mesh : meshes) {
        for (uint32_t set = 0; set < kUVSetCount; ++set) {
            if ((mesh.uvMask & (1u << set)) == 0)
                continue;

            const size_t destination =
                size_t(header.dataStart) + mesh.uvOffsets[set];
            const size_t bytes =
                size_t(mesh.vertexCount) * sizeof(UV);
            put(destination, uvSets[set].data() + mesh.baseVertex, bytes);
        }
    }

    for (size_t submeshIndex = 0;
         submeshIndex < submeshInputs.size(); ++submeshIndex) {
        const Submesh& submesh = submeshes[submeshIndex];
        size_t destination =
            size_t(header.dataStart) + size_t(submesh.indexOffset);

        for (uint32_t index : submeshInputs[submeshIndex].indices) {
            if (submesh.indexSize == 2u) {
                const uint16_t value = static_cast<uint16_t>(index);
                put(destination, &value, sizeof(value));
            } else {
                put(destination, &index, sizeof(index));
            }
            destination += submesh.indexSize;
        }
    }

    return file;
}

// Compatibility overload for existing importers: writes the old packed half2
// Attribute::u/v values as UV0 and marks every mesh as UV0-only.
inline std::vector<uint8_t> write(
    const std::vector<float>& positions,
    const std::vector<Attribute>& attrs,
    const std::vector<MeshInput>& meshInputs,
    const std::vector<SubmeshInput>& submeshInputs)
{
    UVSetArray uvSets;
    uvSets[0].reserve(attrs.size());
    for (const Attribute& attribute : attrs)
        uvSets[0].push_back({attribute.u, attribute.v});

    std::vector<MeshInput> legacyMeshes = meshInputs;
    for (MeshInput& mesh : legacyMeshes)
        mesh.uvMask = kUV0Mask;

    return write(positions, attrs, uvSets, legacyMeshes, submeshInputs);
}

struct View {
    const Header* header = nullptr;
    const Mesh* meshes = nullptr;
    const Submesh* submeshes = nullptr;
    const uint8_t* data = nullptr; // header->dataSize bytes; suitable for one GPU upload

    bool isValid() const {
        return header != nullptr && meshes != nullptr &&
               submeshes != nullptr && data != nullptr;
    }
};

// Zero-allocation runtime view. The backing file memory must remain alive for
// the lifetime of View. The file base address must be at least 4-byte aligned.
// Validates metadata, stream layout and ranges, but does not scan index values.
inline bool load(const void* file, size_t size, View& out) {
    out = {};

    if (file == nullptr || size < sizeof(Header))
        return false;

    const auto* bytes = static_cast<const uint8_t*>(file);
    if ((reinterpret_cast<uintptr_t>(bytes) & (alignof(Header) - 1u)) != 0)
        return false;

    const auto* header = reinterpret_cast<const Header*>(bytes);

    if (std::memcmp(header->magic, "GMSH", 4) != 0 ||
        header->version != kVersion)
        return false;

    if (header->dataStart % 16u != 0 ||
        header->attrOffset % 16u != 0 ||
        header->indexOffset % 16u != 0)
        return false;

    uint64_t meshTableBytes = 0;
    uint64_t meshTableEnd = 0;
    uint64_t submeshTableBytes = 0;
    uint64_t submeshTableEnd = 0;
    uint64_t dataEnd = 0;

    if (!checkedMul(header->meshCount, sizeof(Mesh), meshTableBytes) ||
        !checkedAdd(sizeof(Header), meshTableBytes, meshTableEnd) ||
        header->submeshTableOffset != meshTableEnd ||
        !checkedMul(header->submeshCount, sizeof(Submesh), submeshTableBytes) ||
        !checkedAdd(header->submeshTableOffset, submeshTableBytes, submeshTableEnd) ||
        submeshTableEnd > header->dataStart ||
        !checkedAdd(header->dataStart, header->dataSize, dataEnd) ||
        dataEnd > size)
        return false;

    if (header->vertexCount == 0 || header->meshCount == 0)
        return false;

    uint64_t positionBytes = 0;
    uint64_t attributeBytes = 0;
    uint64_t attributeEnd = 0;
    uint64_t expectedAttrOffset = 0;

    if (!checkedMul(header->vertexCount, sizeof(Position), positionBytes) ||
        !checkedMul(header->vertexCount, sizeof(Attribute), attributeBytes) ||
        !align16Checked(positionBytes, expectedAttrOffset) ||
        header->attrOffset != expectedAttrOffset ||
        !checkedAdd(header->attrOffset, attributeBytes, attributeEnd) ||
        attributeEnd > header->indexOffset ||
        header->indexOffset > header->dataSize)
        return false;

    const auto* meshes =
        reinterpret_cast<const Mesh*>(bytes + sizeof(Header));
    const auto* submeshes =
        reinterpret_cast<const Submesh*>(bytes + header->submeshTableOffset);

    // Check mesh ranges do not overlap and all metadata is finite.
    for (uint32_t i = 0; i < header->meshCount; ++i) {
        const Mesh& mesh = meshes[i];
        const uint64_t meshEnd =
            uint64_t(mesh.baseVertex) + uint64_t(mesh.vertexCount);

        if (mesh.vertexCount == 0 || meshEnd > header->vertexCount ||
            !detail::validUVMask(mesh.uvMask))
            return false;

        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(mesh.posMin[axis]) ||
                !std::isfinite(mesh.posExtent[axis]) ||
                mesh.posExtent[axis] < 0.0f ||
                !std::isfinite(mesh.posMin[axis] + mesh.posExtent[axis]))
                return false;
        }

        for (uint32_t j = 0; j < i; ++j) {
            const Mesh& other = meshes[j];
            const uint64_t otherEnd =
                uint64_t(other.baseVertex) + uint64_t(other.vertexCount);
            if (uint64_t(mesh.baseVertex) < otherEnd &&
                uint64_t(other.baseVertex) < meshEnd)
                return false;
        }
    }

    // Verify that UV stream offsets exactly match the deterministic packed
    // order used by write(): mesh 0 set 0..1, mesh 1 set 0..1, etc.
    uint64_t expectedCursor = 0;
    if (!align16Checked(attributeEnd, expectedCursor))
        return false;

    for (uint32_t i = 0; i < header->meshCount; ++i) {
        const Mesh& mesh = meshes[i];

        for (uint32_t set = 0; set < kUVSetCount; ++set) {
            const bool present = (mesh.uvMask & (1u << set)) != 0;

            if (!present) {
                if (mesh.uvOffsets[set] != 0)
                    return false;
                continue;
            }

            if (expectedCursor > std::numeric_limits<uint32_t>::max() ||
                mesh.uvOffsets[set] != expectedCursor ||
                mesh.uvOffsets[set] % 16u != 0)
                return false;

            uint64_t streamBytes = 0;
            uint64_t streamEnd = 0;
            if (!checkedMul(mesh.vertexCount, sizeof(UV), streamBytes) ||
                !checkedAdd(expectedCursor, streamBytes, streamEnd) ||
                !align16Checked(streamEnd, expectedCursor) ||
                expectedCursor > header->dataSize)
                return false;
        }
    }

    if (expectedCursor != header->indexOffset)
        return false;

    for (uint32_t i = 0; i < header->submeshCount; ++i) {
        const Submesh& submesh = submeshes[i];

        if (submesh.meshIndex >= header->meshCount ||
            submesh.indexCount == 0 ||
            (submesh.indexSize != 2u && submesh.indexSize != 4u))
            return false;

        if (submesh.indexOffset < header->indexOffset ||
            submesh.indexOffset % 16u != 0)
            return false;

        uint64_t indexBytes = 0;
        uint64_t indexEnd = 0;
        if (!checkedMul(submesh.indexCount, submesh.indexSize, indexBytes) ||
            !checkedAdd(submesh.indexOffset, indexBytes, indexEnd) ||
            indexEnd > header->dataSize)
            return false;

        const Mesh& mesh = meshes[submesh.meshIndex];
        const uint32_t expectedIndexSize = mesh.vertexCount <= 65536u ? 2u : 4u;
        if (submesh.indexSize != expectedIndexSize)
            return false;
    }

    out.header = header;
    out.meshes = meshes;
    out.submeshes = submeshes;
    out.data = bytes + header->dataStart;
    return true;
}

inline bool hasUVSet(const Mesh& mesh, uint32_t set) {
    return set < kUVSetCount && (mesh.uvMask & (1u << set)) != 0;
}

// Returns the UV stream's offset relative to View::data. If the requested set
// is absent, returns UV0's offset so the fixed vertex layout can bind UV0.
inline uint32_t getUVOffsetOrUV0(const Mesh& mesh, uint32_t set) {
    if (set < kUVSetCount && hasUVSet(mesh, set))
        return mesh.uvOffsets[set];
    return mesh.uvOffsets[0];
}

// Optional slower validation pass. Checks every decoded index against the
// vertex count of the Submesh's owning Mesh.
inline bool validateIndices(const View& view) {
    if (!view.isValid())
        return false;

    for (uint32_t i = 0; i < view.header->submeshCount; ++i) {
        const Submesh& submesh = view.submeshes[i];
        if (submesh.meshIndex >= view.header->meshCount)
            return false;

        const Mesh& mesh = view.meshes[submesh.meshIndex];
        const uint8_t* indexData = view.data + submesh.indexOffset;

        if (submesh.indexSize == 2u) {
            for (uint32_t index = 0; index < submesh.indexCount; ++index) {
                uint16_t value = 0;
                std::memcpy(&value, indexData + size_t(index) * sizeof(value), sizeof(value));
                if (value >= mesh.vertexCount)
                    return false;
            }
        } else if (submesh.indexSize == 4u) {
            for (uint32_t index = 0; index < submesh.indexCount; ++index) {
                uint32_t value = 0;
                std::memcpy(&value, indexData + size_t(index) * sizeof(value), sizeof(value));
                if (value >= mesh.vertexCount)
                    return false;
            }
        } else {
            return false;
        }
    }

    return true;
}

} // namespace gmesh
