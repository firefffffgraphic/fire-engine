#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>

// Keep this layout synchronized with the GLSL push-constant block.
// The 64-bit address points to this frame slot's FrameConstants buffer.
struct alignas(16) CubePushConstants
{
    uint64_t frameConstantsAddress = 0;
    uint32_t materialIndex = 0;
    uint32_t padding = 0;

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

static_assert(offsetof(CubePushConstants, frameConstantsAddress) == 0);
static_assert(offsetof(CubePushConstants, materialIndex) == 8);
static_assert(offsetof(CubePushConstants, grid) == 16);
static_assert(offsetof(CubePushConstants, animation) == 32);
static_assert(sizeof(CubePushConstants) == 48);
