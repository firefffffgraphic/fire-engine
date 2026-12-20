#pragma once

#include <cstdint>
#include <cstddef>

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

struct alignas(16) MeshPushConstants
{
    uint64_t frameConstantsAddress = 0;
    uint64_t padding = 0;

    glm::mat4 model{ 1.0f };

    glm::vec4 positionMin{ 0.0f };
    glm::vec4 positionExtent{ 0.0f };

    uint32_t materialIndex = 0;
    uint32_t padding2[3]{};
};

static_assert(sizeof(glm::vec4) == 16);
static_assert(sizeof(glm::mat4) == 64);

static_assert(offsetof(MeshPushConstants, frameConstantsAddress) == 0);
static_assert(offsetof(MeshPushConstants, model) == 16);
static_assert(offsetof(MeshPushConstants, positionMin) == 80);
static_assert(offsetof(MeshPushConstants, positionExtent) == 96);
static_assert(offsetof(MeshPushConstants, materialIndex) == 112);

static_assert(sizeof(MeshPushConstants) == 128);