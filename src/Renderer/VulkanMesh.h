#pragma once

#include "gmesh.h"
#include "VulkanBufferPool.h"
#include "VulkanUploadContext.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

class VulkanMesh
{
public:
    VulkanMesh() = default;

    VulkanMesh(const VulkanMesh&) = delete;
    VulkanMesh& operator=(const VulkanMesh&) = delete;

    VulkanMesh(VulkanMesh&&) = delete;
    VulkanMesh& operator=(VulkanMesh&&) = delete;

    bool load(
        const std::string& path,
        VulkanBufferPool& bufferPool,
        VulkanUploadContext& uploadContext)
    {
        if (loaded_)
            return false;

        std::ifstream file(
            path,
            std::ios::binary | std::ios::ate
        );

        if (!file)
            return false;

        const std::streampos endPosition = file.tellg();

        if (endPosition <= 0)
            return false;

        const uint64_t fileSize =
            static_cast<uint64_t>(endPosition);

        if (fileSize > std::numeric_limits<size_t>::max())
            return false;

        fileSize_ = static_cast<size_t>(fileSize);

        file.seekg(0, std::ios::beg);

        // Allocate uint32_t storage to guarantee the alignment
        // required by gmesh::load().
        const size_t wordCount =
            fileSize_ / sizeof(uint32_t) +
            (fileSize_ % sizeof(uint32_t) != 0);

        storage_.resize(wordCount);

        if (!file.read(
            reinterpret_cast<char*>(storage_.data()),
            static_cast<std::streamsize>(fileSize_)))
        {
            reset();
            return false;
        }

        if (!gmesh::load(storage_.data(), fileSize_, view_))
        {
            reset();
            return false;
        }

        if (!gmesh::validateIndices(view_))
        {
            reset();
            return false;
        }

        allocation_ = bufferPool.allocate(
            view_.header->dataSize,
            16
        );

        try
        {
            bufferPool.upload(
                uploadContext,
                allocation_,
                view_.data,
                view_.header->dataSize
            );
        }
        catch (...)
        {
            bufferPool.release(allocation_);
            reset();
            throw;
        }

        loaded_ = true;
        return true;
    }

    bool isLoaded() const
    {
        return loaded_;
    }

    const gmesh::View& getView() const
    {
        return view_;
    }

    const VulkanBufferPool::Allocation& getAllocation() const
    {
        return allocation_;
    }

    glm::mat4 getDefaultModelMatrix() const
    {
        if (!loaded_ || view_.header->meshCount == 0)
            return glm::mat4(1.0f);

        glm::vec3 boundsMin(
            std::numeric_limits<float>::max()
        );

        glm::vec3 boundsMax(
            std::numeric_limits<float>::lowest()
        );

        for (uint32_t i = 0; i < view_.header->meshCount; ++i)
        {
            const gmesh::Mesh& mesh = view_.meshes[i];

            const glm::vec3 meshMin(
                mesh.posMin[0],
                mesh.posMin[1],
                mesh.posMin[2]
            );

            const glm::vec3 meshExtent(
                mesh.posExtent[0],
                mesh.posExtent[1],
                mesh.posExtent[2]
            );

            const glm::vec3 meshMax = meshMin + meshExtent;

            boundsMin = glm::min(boundsMin, meshMin);
            boundsMax = glm::max(boundsMax, meshMax);
        }

        const glm::vec3 center =
            (boundsMin + boundsMax) * 0.5f;

        const glm::vec3 extent =
            boundsMax - boundsMin;

        const float largestDimension =
            std::max(
                extent.x,
                std::max(extent.y, extent.z)
            );

        const float scale =
            largestDimension > 0.00001f
            ? 2.0f / largestDimension
            : 1.0f;

        return
            glm::scale(
                glm::mat4(1.0f),
                glm::vec3(scale)
            ) *
            glm::translate(
                glm::mat4(1.0f),
                -center
            );
    }

private:
    void reset()
    {
        storage_.clear();
        fileSize_ = 0;
        view_ = {};
        allocation_ = {};
        loaded_ = false;
    }

    // Keeps the original file data alive.
    // gmesh::View contains pointers into this storage.
    std::vector<uint32_t> storage_;

    size_t fileSize_ = 0;

    gmesh::View view_{};

    VulkanBufferPool::Allocation allocation_{};

    bool loaded_ = false;
};
