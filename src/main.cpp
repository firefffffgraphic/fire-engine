
#include "FireEngine.h"

#include "Renderer/VulkanFrameData.h"
#include "Renderer/VulkanCommandBuffer.h"
#include "Renderer/VulkanBufferArena.h"
#include "Renderer/VulkanStaticBufferArena.h"
#include "Renderer/VulkanUploadContext.h"
#include "Renderer/VulkanGraphicsPipeline.h"
#include "Renderer/VulkanDescriptors.h"
#include "Renderer/VulkanProfiler.h"
#include "Renderer/CubePushConstants.h"
#include "Renderer/FrameConstants.h"
#include "Renderer/VulkanQueue.h"
#include "Renderer/VulkanContext.h"
#include "Renderer/VulkanWindow.h"
#include "Renderer/VulkanSwapchain.h"
#include "Renderer/Camera.h"
#include "Renderer/CameraController.h"
#include "Renderer/InspectorCameraController.h"

#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include <iostream>
#include <exception>
#include <vector>
#include <array>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <stdexcept>

struct Vertex
{
    float position[3];
    float color[3];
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
        // 1. Initialize FireEngine
        // --------------------------------------------------

        FireEngineConfig config{};

        config.window.width = 1280;
        config.window.height = 720;
        config.window.title = "FireEngine";

        config.renderer.vsync = false;

        config.renderer.framesInFlight = 3;

        config.dynamicVertexBufferSize = 64 * 1024;
        config.dynamicIndexBufferSize = 64 * 1024;
        config.uploadFramesInFlight = 3;

        FireEngine engine(config);
        engine.initialize();

        VulkanContext& context = engine.getContext();
        VulkanQueue& queue = engine.getGraphicsQueue();
        VulkanUploadContext& uploadContext = engine.getUploadContext();
        VulkanWindow& window = engine.getWindow();

        // Global bindless texture descriptor set.
        VulkanDescriptors descriptors(context, 4096);

        std::cout << "FireEngine initialized successfully!\n";

        // --------------------------------------------------
        // 2. Create Cube Geometry
        // --------------------------------------------------

        const std::vector<float> vertices = {
            -0.5f, -0.5f, -0.5f,  1.0f, 0.0f, 0.0f,
             0.5f, -0.5f, -0.5f,  0.0f, 1.0f, 0.0f,
             0.5f,  0.5f, -0.5f,  0.0f, 0.0f, 1.0f,
            -0.5f,  0.5f, -0.5f,  1.0f, 1.0f, 0.0f,

            -0.5f, -0.5f,  0.5f,  1.0f, 0.0f, 1.0f,
             0.5f, -0.5f,  0.5f,  0.0f, 1.0f, 1.0f,
             0.5f,  0.5f,  0.5f,  1.0f, 1.0f, 1.0f,
            -0.5f,  0.5f,  0.5f,  0.5f, 0.5f, 0.5f
        };

        const std::vector<uint32_t> indices = {
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 4, 7, 0, 7, 3,
            1, 2, 6, 1, 6, 5,
            0, 1, 5, 0, 5, 4,
            3, 7, 6, 3, 6, 2
        };

        static_assert(sizeof(Vertex) == sizeof(float) * 6);
        static_assert(sizeof(CubePushConstants) == 48);

        const VkDeviceSize vertexDataSize =
            vertices.size() * sizeof(float);

        const VkDeviceSize indexDataSize =
            indices.size() * sizeof(uint32_t);

        constexpr VkDeviceSize STATIC_VERTEX_BUFFER_SIZE = 64 * 1024;
        constexpr VkDeviceSize STATIC_INDEX_BUFFER_SIZE = 64 * 1024;

        if (vertexDataSize > STATIC_VERTEX_BUFFER_SIZE ||
            indexDataSize > STATIC_INDEX_BUFFER_SIZE)
        {
            throw std::runtime_error(
                "Static buffer arena is too small."
            );
        }

        // --------------------------------------------------
        // 3. Create Static GPU Buffers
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

        const auto staticVertexAllocation =
            staticVertexArena.allocate(
                vertexDataSize,
                alignof(Vertex)
            );

        const auto staticIndexAllocation =
            staticIndexArena.allocate(
                indexDataSize,
                alignof(uint32_t)
            );

        // --------------------------------------------------
        // 4. Upload Geometry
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

        std::cout << "Geometry upload submitted.\n";
        std::cout << "Upload timeline value: "
            << uploadValue << '\n';

        // --------------------------------------------------
        // 5. Create Graphics Pipeline
        // --------------------------------------------------

        auto& frames = engine.getFrames();

        VulkanGraphicsPipeline graphicsPipeline(
            context,
            frames[0]->getRenderTarget().getColorFormat(),
            frames[0]->getRenderTarget().getDepthFormat(),
            descriptors.getLayout(),
            "shaders/compiled/cube.vert.spv",
            "shaders/compiled/cube.frag.spv"
        );

        // --------------------------------------------------
        // 6. Create Cameras
        // --------------------------------------------------

        constexpr float CAMERA_FOV = 45.0f;

        const VkExtent2D initialExtent =
            engine.getSwapchain().getExtent();

        if (initialExtent.width == 0 ||
            initialExtent.height == 0)
        {
            throw std::runtime_error(
                "Swapchain has an invalid initial extent."
            );
        }

        const float initialAspectRatio =
            static_cast<float>(initialExtent.width) /
            static_cast<float>(initialExtent.height);

        // Player camera: free-fly movement.
        Camera playerCamera;

        playerCamera.setPosition({ 0.0f, 0.0f, 8.0f });
        playerCamera.setTarget({ 0.0f, 0.0f, 0.0f });
        playerCamera.setUp({ 0.0f, 1.0f, 0.0f });

        playerCamera.setPerspective(
            CAMERA_FOV,
            initialAspectRatio,
            0.1f,
            1000.0f
        );

        // Inspector camera: orbit around the scene origin.
        Camera inspectorCamera;

        inspectorCamera.setPosition({ 0.0f, 0.0f, 8.0f });
        inspectorCamera.setTarget({ 0.0f, 0.0f, 0.0f });
        inspectorCamera.setUp({ 0.0f, 1.0f, 0.0f });

        inspectorCamera.setPerspective(
            CAMERA_FOV,
            initialAspectRatio,
            0.1f,
            1000.0f
        );

        CameraController playerController(
            playerCamera,
            window.getHandle()
        );

        InspectorCameraController inspectorController(
            inspectorCamera,
            window.getHandle(),
            glm::vec3(0.0f)
        );

        // Start in Inspector mode.
        bool inspectorMode = true;

        // PlayerController captures the cursor in its constructor.
        // Release it because Inspector mode is the default.
        playerController.setMouseCaptured(false);
        inspectorController.setEnabled(true);

        Camera* activeCamera = &inspectorCamera;

        // F1/F2 key edge detection.
        bool previousF1State = false;
        bool previousF2State = false;

        // --------------------------------------------------
        // 7. Benchmark Configuration
        // --------------------------------------------------

        VulkanProfiler profiler(
            config.renderer.showPresentationFps
        );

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

        std::cout
            << "\n--- GPU Instancing Benchmark ---\n"
            << "1 - 1 cube\n"
            << "2 - 100 cubes\n"
            << "3 - 1,000 cubes\n"
            << "4 - 10,000 cubes\n"
            << "5 - 100,000 cubes\n"
            << "--------------------------------\n";

        std::cout
            << "\n--- Camera Modes ---\n"
            << "F1 - Player camera\n"
            << "F2 - Inspector camera (default)\n"
            << "\n--- Player Camera ---\n"
            << "WASD - Move\n"
            << "Space / Ctrl - Up / Down\n"
            << "Mouse - Look around\n"
            << "Shift - Move faster\n"
            << "Escape - Release / capture mouse\n"
            << "Left click - Recapture mouse\n"
            << "\n--- Inspector Camera ---\n"
            << "Alt + Left Mouse - Orbit\n"
            << "Alt + Middle Mouse - Pan\n"
            << "Alt + Right Mouse - Dolly\n"
            << "Mouse wheel - Zoom\n"
            << "-----------------------\n";

        const VkClearColorValue clearColor = {
            { 0.02f, 0.03f, 0.08f, 1.0f }
        };

        const auto startTime =
            std::chrono::steady_clock::now();

        auto previousFrameTime = startTime;

        // --------------------------------------------------
        // 8. Main Loop
        // --------------------------------------------------

        while (engine.isRunning())
        {
            // --------------------------------------------------
            // 8.1. Delta Time
            // --------------------------------------------------

            const auto currentFrameTime =
                std::chrono::steady_clock::now();

            const float deltaTime =
                std::chrono::duration<float>(
                    currentFrameTime - previousFrameTime
                ).count();

            previousFrameTime = currentFrameTime;

            // --------------------------------------------------
            // 8.2. Camera Mode Switching
            // --------------------------------------------------

            const bool f1Down =
                glfwGetKey(
                    window.getHandle(),
                    GLFW_KEY_F1
                ) == GLFW_PRESS;

            const bool f2Down =
                glfwGetKey(
                    window.getHandle(),
                    GLFW_KEY_F2
                ) == GLFW_PRESS;

            // F1: switch to Player camera.
            if (f1Down && !previousF1State)
            {
                inspectorMode = false;

                inspectorController.setEnabled(false);
                playerController.setMouseCaptured(true);

                activeCamera = &playerCamera;

                std::cout << "Player camera active.\n";
            }

            // F2: switch to Inspector camera.
            if (f2Down && !previousF2State)
            {
                inspectorMode = true;

                playerController.setMouseCaptured(false);
                inspectorController.setEnabled(true);

                activeCamera = &inspectorCamera;

                std::cout << "Inspector camera active.\n";
            }

            previousF1State = f1Down;
            previousF2State = f2Down;

            // Update only the active camera controller.
            if (inspectorMode)
            {
                inspectorController.update(deltaTime);
            }
            else
            {
                playerController.update(deltaTime);
            }

            // --------------------------------------------------
            // 8.3. Begin Frame
            // --------------------------------------------------

            VulkanFrameData* frame = engine.beginFrame();

            if (config.renderer.showPresentationFps &&
                engine.wasLastFramePresented())
            {
                profiler.recordPresentedFrame();
            }

            if (!frame)
                continue;

            // --------------------------------------------------
            // 8.4. Get Current Render Extent
            // --------------------------------------------------

            const VkExtent2D renderExtent =
                engine.getSwapchain().getExtent();

            if (renderExtent.width == 0 ||
                renderExtent.height == 0)
            {
                continue;
            }

            const float aspectRatio =
                static_cast<float>(renderExtent.width) /
                static_cast<float>(renderExtent.height);

            activeCamera->setAspectRatio(aspectRatio);

            // --------------------------------------------------
            // 8.5. Benchmark Input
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
            // 8.6. Collect GPU Timing Results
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
            profiler.beginCpuFrame();

            // --------------------------------------------------
            // 8.7. Calculate Instance Parameters
            // --------------------------------------------------

            const auto frameStart =
                std::chrono::steady_clock::now();

            const float elapsedTime =
                std::chrono::duration<float>(
                    frameStart - startTime
                ).count();

            constexpr float GRID_SPACING = 0.8f;
            constexpr float CUBE_SCALE = 0.65f;

            const uint32_t gridWidth =
                static_cast<uint32_t>(
                    std::ceil(
                        std::sqrt(
                            static_cast<float>(activeCubeCount)
                        )
                    )
                    );

            const uint32_t gridHeight =
                (activeCubeCount + gridWidth - 1) / gridWidth;

            FrameConstants frameConstants{};

            frameConstants.viewProjection =
                activeCamera->getViewProjectionMatrix();

            frameConstants.cameraPosition = glm::vec4(
                activeCamera->getPosition(),
                1.0f
            );

            frameConstants.frameData = glm::vec4(
                elapsedTime,
                deltaTime,
                0.0f,
                0.0f
            );

            // Each frame slot owns its own constants buffer. Its previous
            // GPU use has completed before beginFrame() returns this slot.
            frame->writeFrameConstants(frameConstants);

            CubePushConstants pushConstants{};

            pushConstants.frameConstantsAddress =
                static_cast<uint64_t>(
                    frame->getFrameConstantsDeviceAddress()
                );

            // UINT32_MAX selects the shader fallback until a real texture is
            // registered. Replace this with descriptors.addTexture(...) index.
            pushConstants.materialIndex = UINT32_MAX;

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

            profiler.recordMatrixGenerationTime(
                elapsedMilliseconds(
                    frameStart,
                    std::chrono::steady_clock::now()
                )
            );

            // --------------------------------------------------
            // 8.8. Record Rendering Commands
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

            descriptors.bind(cmd, graphicsPipeline.getLayout());

            vkCmdPushConstants(
                cmd,
                graphicsPipeline.getLayout(),
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                sizeof(CubePushConstants),
                &pushConstants
            );

            VkViewport viewport{};
            viewport.x = 0.0f;
            viewport.y = 0.0f;
            viewport.width =
                static_cast<float>(renderExtent.width);
            viewport.height =
                static_cast<float>(renderExtent.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;

            vkCmdSetViewport(
                cmd,
                0,
                1,
                &viewport
            );

            VkRect2D scissor{};
            scissor.offset = { 0, 0 };
            scissor.extent = renderExtent;

            vkCmdSetScissor(
                cmd,
                0,
                1,
                &scissor
            );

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

            const auto recordingEnd =
                std::chrono::steady_clock::now();

            profiler.recordCommandRecordingTime(
                elapsedMilliseconds(
                    recordingStart,
                    recordingEnd
                )
            );

            // --------------------------------------------------
            // 8.9. Submit Frame Through FireEngine
            // --------------------------------------------------

            const auto submissionStart =
                std::chrono::steady_clock::now();

            engine.endFrame();

            const auto submissionEnd =
                std::chrono::steady_clock::now();

            profiler.recordSubmissionTime(
                elapsedMilliseconds(
                    submissionStart,
                    submissionEnd
                )
            );

            profiler.recordRenderedFrame();
            profiler.endCpuFrame();

            // --------------------------------------------------
            // 8.10. Resource Lifetime Tracking
            // --------------------------------------------------

            const uint64_t frameValue =
                queue.getLastSubmittedValue();

            staticVertexArena.markUsed(frameValue);
            staticIndexArena.markUsed(frameValue);

            const uint64_t completedTimelineValue =
                queue.getCompletedValue();

            descriptors.collectGarbage(completedTimelineValue);
            context.collectGarbage(completedTimelineValue);

            profiler.updateWindowTitle(window);
        }

        std::cout << "\nRender loop finished.\n";
        std::cout << "Last submitted timeline value: "
            << queue.getLastSubmittedValue() << '\n';
        std::cout << "Completed timeline value: "
            << queue.getCompletedValue() << '\n';
    }
    catch (const std::exception& e)
    {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
