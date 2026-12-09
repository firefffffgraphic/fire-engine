
#pragma once

#include <glm/glm.hpp>

#include <cstddef>

struct alignas(16) CubePushConstants
{
    glm::mat4 viewProjection{ 1.0f };

    // x = grid width
    // y = grid height
    // z = spacing
    // w = cube scale
    glm::vec4 grid{ 1.0f, 1.0f, 0.8f, 0.65f };

    // x = elapsed time
    // y = rotation speed
    // z,w = reserved
    glm::vec4 animation{ 0.0f, 0.5f, 0.0f, 0.0f };
};

static_assert(offsetof(CubePushConstants, viewProjection) == 0);
static_assert(offsetof(CubePushConstants, grid) == 64);
static_assert(offsetof(CubePushConstants, animation) == 80);
static_assert(sizeof(CubePushConstants) == 96);
