
#include "Renderer/VulkanWindow.h"
#include "Renderer/VulkanContext.h"
#include "Renderer/VulkanQueue.h"
#include "Renderer/VulkanSwapchain.h"
#include "Renderer/VulkanSync.h"
#include "Renderer/VulkanFrameData.h"
#include "Renderer/VulkanCommandBuffer.h"
#include "Renderer/VulkanPresenter.h"
#include "Renderer/VulkanBuffer.h"
#include "Renderer/VulkanBufferArena.h"
#include "Renderer/VulkanStaticBufferArena.h"
#include "Renderer/VulkanUploadContext.h"
#include "Renderer/VulkanGraphicsPipeline.h"
#include "Renderer/VulkanProfiler.h"
#include "Renderer/RendererConfig.h"
#include "Renderer/CubePushConstants.h"

#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <iostream>
#include <exception>
#include <vector>
#include <memory>
#include <cstdint>
#include <array>
#include <chrono>
#include <stdexcept>
#include <cmath>
#include <algorithm>

struct Vertex
{
    float position[3];
    float color[3];
};

// Waits for the GPU before any resource declared earlier is destroyed.
// Declared after all other renderer objects, so it is destroyed first
// during stack unwinding (including when an exception escapes the loop).
struct DeviceIdleGuard
{
    VkDevice device = VK_NULL_HANDLE;

    explicit DeviceIdleGuard(VkDevice device) : device(device) {}

    ~DeviceIdleGuard()
    {
        if (device != VK_NULL_HANDLE)
            vkDeviceWaitIdle(device);
    }

    DeviceIdleGuard(const DeviceIdleGuard&) = delete;
    DeviceIdleGuard& operator=(const DeviceIdleGuard&) = delete;
};

static double elapsedMilliseconds(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(
        end - start
    ).count();
}

int main()
{
    try
    {
        // --------------------------------------------------
        // 1. Initialize Vulkan
        // --------------------------------------------------

        constexpr uint32_t WIDTH = 1280;
        constexpr uint32_t HEIGHT = 720;

        RendererConfig rendererConfig{};
        rendererConfig.framesInFlight = 3;

        const uint32_t MAX_FRAMES_IN_FLIGHT =
            rendererConfig.framesInFlight;

        constexpr VkDeviceSize DYNAMIC_VERTEX_BUFFER_SIZE =
            64 * 1024;

        constexpr VkDeviceSize DYNAMIC_INDEX_BUFFER_SIZE =
            64 * 1024;

        constexpr VkDeviceSize STATIC_VERTEX_BUFFER_SIZE =
            64 * 1024;

        constexpr VkDeviceSize STATIC_INDEX_BUFFER_SIZE =
            64 * 1024;

        VulkanWindow window(WIDTH, HEIGHT, "FireEngine");
        VulkanContext context(window);

        VulkanSwapchain swapchain(context, window);

        VulkanSync sync(
            context,
            MAX_FRAMES_IN_FLIGHT,
            swapchain.getImageCount()
        );

        // --------------------------------------------------
        // 2. Create Frame Data
        // --------------------------------------------------

        std::vector<std::unique_ptr<VulkanFrameData>> frames;
        frames.reserve(MAX_FRAMES_IN_FLIGHT);

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        {
            frames.push_back(
                std::make_unique<VulkanFrameData>(
                    context,
                    WIDTH,
                    HEIGHT,
                    DYNAMIC_VERTEX_BUFFER_SIZE,
                    DYNAMIC_INDEX_BUFFER_SIZE
                )
            );
        }

        // --------------------------------------------------
        // 3. Create Queue and Upload Context
        // --------------------------------------------------

        VulkanQueue queue(context);

        VulkanUploadContext uploadContext(
            context,
            queue,
            3
        );

        // --------------------------------------------------
        // 4. Deferred Destruction Test
        // --------------------------------------------------

        std::cout << "\n--- Deferred Destruction Test ---\n";

        const size_t pendingBefore =
            context.getPendingDeletionCount();

        uint64_t testUploadValue = 0;

        {
            const uint8_t testData[256] = {};

            VulkanBuffer testBuffer(
                context,
                sizeof(testData),
                VK_BUFFER_USAGE_TRANSFER_DST_BIT
            );

            uploadContext.begin();

            uploadContext.upload(
                testData,
                sizeof(testData),
                testBuffer
            );

            testUploadValue = uploadContext.submit();

            std::cout << "Upload submitted at timeline value: "
                << testUploadValue << '\n';
        }

        const size_t pendingAfterDestroy =
            context.getPendingDeletionCount();

        std::cout << "Pending deletions after destruction: "
            << pendingAfterDestroy << '\n';

        context.collectGarbage(0);

        const size_t pendingAfterEarlyCollection =
            context.getPendingDeletionCount();

        std::cout << "Pending deletions after early collection: "
            << pendingAfterEarlyCollection << '\n';

        queue.waitForValue(testUploadValue);

        context.collectGarbage(queue.getCompletedValue());

        const size_t pendingAfterCompletion =
            context.getPendingDeletionCount();

        std::cout << "Pending deletions after GPU completion: "
            << pendingAfterCompletion << '\n';

        if (
            pendingAfterDestroy == pendingBefore + 1 &&
            pendingAfterEarlyCollection == pendingAfterDestroy &&
            pendingAfterCompletion == pendingBefore
            )
        {
            std::cout << "Deferred destruction test PASSED!\n";
        }
        else
        {
            std::cout << "Deferred destruction test FAILED!\n";
        }

        std::cout << "--------------------------------\n\n";

        // --------------------------------------------------
        // 5. Cube Geometry - 8 Shared Vertices
        // --------------------------------------------------

        const std::vector<float> vertices = {
            // Position                 Color
            -0.5f, -0.5f, -0.5f,       1.0f, 0.0f, 0.0f,
             0.5f, -0.5f, -0.5f,       0.0f, 1.0f, 0.0f,
             0.5f,  0.5f, -0.5f,       0.0f, 0.0f, 1.0f,
            -0.5f,  0.5f, -0.5f,       1.0f, 1.0f, 0.0f,

            -0.5f, -0.5f,  0.5f,       1.0f, 0.0f, 1.0f,
             0.5f, -0.5f,  0.5f,       0.0f, 1.0f, 1.0f,
             0.5f,  0.5f,  0.5f,       1.0f, 1.0f, 1.0f,
            -0.5f,  0.5f,  0.5f,       0.5f, 0.5f, 0.5f
        };

        const std::vector<uint32_t> indices = {
            // Back
            0, 2, 1, 0, 3, 2,

            // Front
            4, 5, 6, 4, 6, 7,

            // Left
            0, 4, 7, 0, 7, 3,

            // Right
            1, 2, 6, 1, 6, 5,

            // Bottom
            0, 1, 5, 0, 5, 4,

            // Top
            3, 7, 6, 3, 6, 2
        };

        static_assert(sizeof(Vertex) == sizeof(float) * 6);
        static_assert(sizeof(CubePushConstants) == 96);

        const VkDeviceSize vertexDataSize =
            vertices.size() * sizeof(float);

        const VkDeviceSize indexDataSize =
            indices.size() * sizeof(uint32_t);

        if (vertexDataSize > STATIC_VERTEX_BUFFER_SIZE)
        {
            throw std::runtime_error(
                "Static vertex arena is too small."
            );
        }

        if (indexDataSize > STATIC_INDEX_BUFFER_SIZE)
        {
            throw std::runtime_error(
                "Static index arena is too small."
            );
        }

        std::cout << "Cube geometry created!\n";
        std::cout << "Vertices: " << vertices.size() / 6 << '\n';
        std::cout << "Indices: " << indices.size() << '\n';
        std::cout << "Vertex data: " << vertexDataSize << " bytes\n";
        std::cout << "Index data: " << indexDataSize << " bytes\n";

        // --------------------------------------------------
        // 6. Create Device-Local Static Arenas
        // --------------------------------------------------

        VulkanStaticBufferArena staticVertexArena(
            context,
            STATIC_VERTEX_BUFFER_SIZE,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
        );

        VulkanStaticBufferArena staticIndexArena(
            context,
            STATIC_INDEX_BUFFER_SIZE,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        );

        const VulkanStaticBufferArena::Allocation staticVertexAllocation =
            staticVertexArena.allocate(
                vertexDataSize,
                alignof(Vertex)
            );

        const VulkanStaticBufferArena::Allocation staticIndexAllocation =
            staticIndexArena.allocate(
                indexDataSize,
                alignof(uint32_t)
            );

        std::cout << "Device-local static arenas created!\n";

        // --------------------------------------------------
        // 7. Upload Geometry Asynchronously
        // --------------------------------------------------

        uploadContext.begin();

        staticVertexArena.upload(
            uploadContext,
            staticVertexAllocation,
            vertices.data(),
            vertexDataSize
        );

        staticIndexArena.upload(
            uploadContext,
            staticIndexAllocation,
            indices.data(),
            indexDataSize
        );

        const uint64_t uploadValue = uploadContext.submit();

        std::cout << "Geometry upload submitted asynchronously.\n";
        std::cout << "Upload timeline value: "
            << uploadValue << '\n';

        // --------------------------------------------------
        // 8. Create Graphics Pipeline
        // --------------------------------------------------

        VulkanGraphicsPipeline graphicsPipeline(
            context,
            frames[0]->getRenderTarget().getColorFormat(),
            frames[0]->getRenderTarget().getDepthFormat(),
            "shaders/compiled/cube.vert.spv",
            "shaders/compiled/cube.frag.spv"
        );

        // --------------------------------------------------
        // 9. Camera / Projection
        // --------------------------------------------------

        constexpr float CAMERA_FOV = 45.0f;

        const float aspectRatio =
            static_cast<float>(WIDTH) /
            static_cast<float>(HEIGHT);

        glm::mat4 projection = glm::perspective(
            glm::radians(CAMERA_FOV),
            aspectRatio,
            0.1f,
            1000.0f
        );

        projection[1][1] *= -1.0f;

        // --------------------------------------------------
        // 10. Initialize Presenter and Profiler
        // --------------------------------------------------

        VulkanPresenter presenter(
            context,
            window,
            swapchain,
            sync,
            frames,
            queue
        );

        VulkanProfiler profiler;

        DeviceIdleGuard deviceIdleGuard(context.getDevice());

        std::cout << "FireEngine initialized successfully!\n";

        // --------------------------------------------------
        // 11. Benchmark Configuration
        // --------------------------------------------------

        const std::array<uint32_t, 5> cubeCounts = {
            1,
            100,
            1000,
            10000,
            100000
        };

        const std::array<int, 5> benchmarkKeys = {
            GLFW_KEY_1,
            GLFW_KEY_2,
            GLFW_KEY_3,
            GLFW_KEY_4,
            GLFW_KEY_5
        };

        std::array<bool, 5> previousKeyStates{};

        uint32_t activeCubeCount = 1;

        std::cout << "\n--- GPU Instancing Benchmark ---\n"
            << "1 - 1 cube\n"
            << "2 - 100 cubes\n"
            << "3 - 1,000 cubes\n"
            << "4 - 10,000 cubes\n"
            << "5 - 100,000 cubes\n"
            << "-------------------------------\n\n";

        const VkClearColorValue clearColor = {
            { 0.02f, 0.03f, 0.08f, 1.0f }
        };

        const auto startTime =
            std::chrono::steady_clock::now();

        // --------------------------------------------------
        // 12. Main Loop
        // --------------------------------------------------

        while (!window.shouldClose())
        {
            window.pollEvents();

            // --------------------------------------------------
            // 12.1. Benchmark Input
            // --------------------------------------------------

            for (size_t i = 0; i < benchmarkKeys.size(); ++i)
            {
                const bool keyDown =
                    glfwGetKey(
                        window.getHandle(),
                        benchmarkKeys[i]
                    ) == GLFW_PRESS;

                if (keyDown && !previousKeyStates[i])
                {
                    activeCubeCount = cubeCounts[i];

                    std::cout << "Benchmark cube count: "
                        << activeCubeCount << '\n';
                }

                previousKeyStates[i] = keyDown;
            }

            // --------------------------------------------------
            // 12.2. Presentation and FPS
            // --------------------------------------------------

            if (presenter.presentLatestCompletedFrame())
            {
                profiler.recordPresentedFrame();
            }

            // --------------------------------------------------
            // 12.3. Collect Completed GPU Timing Results
            // --------------------------------------------------

            const uint64_t completedValue =
                queue.getCompletedValue();

            for (auto& frameData : frames)
            {
                frameData->collectGpuTime(completedValue);

                double gpuMilliseconds = 0.0;

                if (frameData->consumeGpuTimeMs(gpuMilliseconds))
                {
                    profiler.addGpuTimeSample(gpuMilliseconds);
                }
            }

            profiler.updateWindowTitle(window);

            // --------------------------------------------------
            // 12.4. Acquire a Reusable Frame
            // --------------------------------------------------

            VulkanFrameData* frame = presenter.beginFrame();

            if (!frame)
                continue;

            profiler.beginCpuFrame();

            const auto currentTime =
                std::chrono::steady_clock::now();

            const float elapsedTime =
                std::chrono::duration<float>(
                    currentTime - startTime
                ).count();

            // --------------------------------------------------
            // 12.5. Calculate GPU Instance Parameters
            // --------------------------------------------------

            const auto matrixStart =
                std::chrono::steady_clock::now();

            constexpr float GRID_SPACING = 0.8f;
            constexpr float CUBE_SCALE = 0.65f;

            const uint32_t gridWidth = std::min(
                activeCubeCount,
                static_cast<uint32_t>(
                    std::ceil(
                        std::sqrt(
                            static_cast<float>(activeCubeCount) *
                            aspectRatio
                        )
                    )
                    )
            );

            const uint32_t gridHeight =
                (activeCubeCount + gridWidth - 1) / gridWidth;

            const float halfGridWidth =
                (static_cast<float>(gridWidth) - 1.0f) *
                GRID_SPACING * 0.5f +
                CUBE_SCALE * 0.5f;

            const float halfGridHeight =
                (static_cast<float>(gridHeight) - 1.0f) *
                GRID_SPACING * 0.5f +
                CUBE_SCALE * 0.5f;

            const float halfFovRadians =
                glm::radians(CAMERA_FOV) * 0.5f;

            const float verticalDistance =
                halfGridHeight / std::tan(halfFovRadians);

            const float horizontalDistance =
                halfGridWidth /
                (std::tan(halfFovRadians) * aspectRatio);

            const float cameraDistance =
                std::max(
                    8.0f,
                    std::max(
                        verticalDistance,
                        horizontalDistance
                    ) * 1.15f
                );

            const glm::mat4 view = glm::lookAt(
                glm::vec3(0.0f, 0.0f, cameraDistance),
                glm::vec3(0.0f),
                glm::vec3(0.0f, 1.0f, 0.0f)
            );

            CubePushConstants pushConstants{};

            pushConstants.viewProjection = projection * view;

            pushConstants.grid = glm::vec4(
                static_cast<float>(gridWidth),
                static_cast<float>(gridHeight),
                GRID_SPACING,
                CUBE_SCALE
            );

            pushConstants.animation = glm::vec4(
                elapsedTime,
                0.5f,
                0.0f,
                0.0f
            );

            const auto matrixEnd =
                std::chrono::steady_clock::now();

            profiler.recordMatrixGenerationTime(
                elapsedMilliseconds(matrixStart, matrixEnd)
            );

            // --------------------------------------------------
            // 12.6. Record Rendering Commands
            // --------------------------------------------------

            const auto recordingStart =
                std::chrono::steady_clock::now();

            VulkanCommandBuffer& commandBuffer =
                frame->getRenderCommandBuffer();

            commandBuffer.beginRendering(
                frame->getRenderTarget(),
                clearColor
            );

            VkCommandBuffer cmd =
                commandBuffer.getHandle();

            vkCmdBindPipeline(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                graphicsPipeline.getHandle()
            );

            vkCmdPushConstants(
                cmd,
                graphicsPipeline.getLayout(),
                VK_SHADER_STAGE_VERTEX_BIT,
                0,
                sizeof(CubePushConstants),
                &pushConstants
            );

            VkViewport viewport{};

            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width = static_cast<float>(WIDTH);
            viewport.height = static_cast<float>(HEIGHT);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;

            vkCmdSetViewport(cmd, 0, 1, &viewport);

            VkRect2D scissor{};

            scissor.offset = { 0, 0 };
            scissor.extent = { WIDTH, HEIGHT };

            vkCmdSetScissor(cmd, 0, 1, &scissor);

            VkBuffer vertexBuffer =
                staticVertexArena.getHandle();

            VkDeviceSize vertexOffset =
                staticVertexAllocation.offset;

            vkCmdBindVertexBuffers(
                cmd,
                0,
                1,
                &vertexBuffer,
                &vertexOffset
            );

            vkCmdBindIndexBuffer(
                cmd,
                staticIndexArena.getHandle(),
                staticIndexAllocation.offset,
                VK_INDEX_TYPE_UINT32
            );

            vkCmdDrawIndexed(
                cmd,
                static_cast<uint32_t>(indices.size()),
                activeCubeCount,
                0,
                0,
                0
            );

            commandBuffer.endRendering();

            frame->end();

            const auto recordingEnd =
                std::chrono::steady_clock::now();

            profiler.recordCommandRecordingTime(
                elapsedMilliseconds(recordingStart, recordingEnd)
            );

            // --------------------------------------------------
            // 12.7. Submit Offscreen Rendering
            // --------------------------------------------------

            const auto submissionStart =
                std::chrono::steady_clock::now();

            presenter.submitFrame();

            const auto submissionEnd =
                std::chrono::steady_clock::now();

            profiler.recordSubmissionTime(
                elapsedMilliseconds(submissionStart, submissionEnd)
            );

            profiler.recordRenderedFrame();
            profiler.endCpuFrame();

            profiler.updateWindowTitle(window);

            // --------------------------------------------------
            // 12.8. Resource Lifetime Tracking
            // --------------------------------------------------

            const uint64_t frameValue =
                queue.getLastSubmittedValue();

            staticVertexArena.markUsed(frameValue);
            staticIndexArena.markUsed(frameValue);

            context.collectGarbage(
                queue.getCompletedValue()
            );
        }

        // --------------------------------------------------
        // 13. Shutdown
        // --------------------------------------------------

        vkDeviceWaitIdle(context.getDevice());

        context.collectGarbage(queue.getCompletedValue());

        std::cout << "Vulkan device is idle. Safe to shut down.\n";

        std::cout << "Last submitted timeline value: "
            << queue.getLastSubmittedValue() << '\n';

        std::cout << "Completed timeline value: "
            << queue.getCompletedValue() << '\n';

        std::cout << "Pending buffer deletions: "
            << context.getPendingDeletionCount() << '\n';
    }
    catch (const std::exception& e)
    {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
