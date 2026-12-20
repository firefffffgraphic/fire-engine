
#include "FireEngine.h"

#include "Renderer/VulkanFrameData.h"
#include "Renderer/VulkanCommandBuffer.h"
#include "Renderer/VulkanGraphicsPipeline.h"
#include "Renderer/VulkanDescriptors.h"
#include "Renderer/VulkanProfiler.h"
#include "Renderer/FrameConstants.h"
#include "Renderer/MeshPushConstants.h"
#include "Renderer/VulkanQueue.h"
#include "Renderer/VulkanContext.h"
#include "Renderer/VulkanWindow.h"
#include "Renderer/VulkanSwapchain.h"
#include "Renderer/VulkanStaticBufferArena.h"
#include "Renderer/VulkanUploadContext.h"
#include "Renderer/VulkanMesh.h"
#include "Renderer/Camera.h"
#include "Renderer/CameraController.h"
#include "Renderer/InspectorCameraController.h"
#include "Renderer/Material.h"
#include "Renderer/VulkanTexture.h"
#include "Renderer/MaterialManager.h"
#include "Renderer/ImageLoader.h"

#include <GLFW/glfw3.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <iostream>
#include <exception>
#include <chrono>
#include <stdexcept>
#include <cstdint>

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
        config.window.title = "FireEngine - GMesh Test";

        config.renderer.vsync = false;
        config.renderer.framesInFlight = 3;

        config.dynamicVertexBufferSize = 64 * 1024;
        config.dynamicIndexBufferSize = 64 * 1024;
        config.uploadFramesInFlight = 3;

        FireEngine engine(config);
        engine.initialize();

        VulkanContext& context = engine.getContext();
        VulkanQueue& queue = engine.getGraphicsQueue();
        VulkanWindow& window = engine.getWindow();

        VulkanUploadContext& uploadContext =
            engine.getUploadContext();

        auto& frames = engine.getFrames();

        std::cout << "FireEngine initialized successfully!\n";

        // --------------------------------------------------
        // 2. Create static mesh arena
        // --------------------------------------------------

        constexpr VkDeviceSize MESH_ARENA_SIZE =
            64ull * 1024ull * 1024ull;

        VulkanStaticBufferArena meshArena(
            context,
            MESH_ARENA_SIZE,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        );

        // --------------------------------------------------
        // 3. Load GMesh
        // --------------------------------------------------

        VulkanMesh mesh;

        uploadContext.begin();

        if (!mesh.load(
            "assets/models/model.gmesh",
            meshArena,
            uploadContext))
        {
            throw std::runtime_error(
                "Failed to load GMesh model."
            );
        }

        const uint64_t uploadValue =
            uploadContext.submit();

        // Wait for the upload before using the mesh.
        queue.waitForValue(uploadValue);

        const gmesh::View& meshView =
            mesh.getView();

        const auto& meshAllocation =
            mesh.getAllocation();

        std::cout << "\nGMesh loaded successfully.\n";
        std::cout << "Meshes: "
            << meshView.header->meshCount << '\n';
        std::cout << "Submeshes: "
            << meshView.header->submeshCount << '\n';
        std::cout << "Vertices: "
            << meshView.header->vertexCount << '\n';
        std::cout << "GPU data size: "
            << meshView.header->dataSize
            << " bytes\n";

        // --------------------------------------------------
        // 4. Create descriptors and material storage
        // --------------------------------------------------

        VulkanDescriptors descriptors(context, 4096);

        // Separate storage-buffer arena for GPU materials.
        VulkanStaticBufferArena materialArena(
            context,
            1024 * 1024,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        );

        MaterialManager materialManager(
            materialArena,
            uploadContext
        );

        // GMesh stores material indices in its submeshes.
        // Create enough entries so those indices remain valid.
        uint32_t requiredMaterialCount = 1;

        for (uint32_t i = 0;
            i < meshView.header->submeshCount;
            ++i)
        {
            const uint32_t index =
                meshView.submeshes[i].material;

            if (index != gmesh::kInvalidIndex)
                requiredMaterialCount =
                std::max(requiredMaterialCount, index + 1);
        }

        // --------------------------------------------------
        // Create a temporary 1x1 green base-color texture
        // --------------------------------------------------

        const uint8_t greenPixel[] =
        {
            0,   // R
            255, // G
            0,   // B
            255  // A
        };

        auto greenTexture = std::make_shared<VulkanTexture>(
            context,
            descriptors,
            1,
            1,
            TextureFiltering::Nearest,
            TextureColorSpace::SRGB
        );

        // VulkanTexture::upload() begins and submits its own upload.
        const uint64_t textureUploadValue =
            greenTexture->upload(
                uploadContext,
                greenPixel,
                sizeof(greenPixel)
            );

        queue.waitForValue(textureUploadValue);

        // --------------------------------------------------
// Load base-color texture from disk
// --------------------------------------------------

        ImageData baseColorImage =
            ImageLoader::loadRGBA8(
                "assets/textures/basecolor.png"
            );

        auto baseColorTexture = std::make_shared<VulkanTexture>(
            context,
            descriptors,
            baseColorImage.width,
            baseColorImage.height,
            TextureFiltering::Linear,
            TextureColorSpace::SRGB
        );

        const uint64_t basetextureUploadValue =
            baseColorTexture->upload(
                uploadContext,
                baseColorImage.pixels.data(),
                baseColorImage.pixels.size()
            );

        queue.waitForValue(basetextureUploadValue);

        // --------------------------------------------------
        // Create materials
        // --------------------------------------------------

        for (uint32_t i = 0; i < requiredMaterialCount; ++i)
        {
            Material material;

            material.baseColorFactor = glm::vec4(1.0f);
            material.baseColorTexture = baseColorTexture;

            materialManager.addMaterial(std::move(material));
        }

        // Upload the material array.
        const uint64_t materialUploadValue =
            materialManager.upload();

        queue.waitForValue(materialUploadValue);

        // Bind the material storage buffer at descriptor binding 1.
        descriptors.setMaterialBuffer(
            materialManager.getDescriptorInfo()
        );

        // --------------------------------------------------
        // 5. Create graphics pipeline
        // --------------------------------------------------

        VulkanGraphicsPipeline graphicsPipeline(
            context,
            frames[0]->getRenderTarget().getColorFormat(),
            frames[0]->getRenderTarget().getDepthFormat(),
            descriptors.getLayout(),
            "shaders/compiled/model.vert.spv",
            "shaders/compiled/model.frag.spv"
        );

        std::cout << "GMesh pipeline created.\n";

        // --------------------------------------------------
        // 6. Model transform
        // --------------------------------------------------

        const glm::mat4 modelMatrix =
            mesh.getDefaultModelMatrix();

        // --------------------------------------------------
        // 7. Create cameras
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

        bool inspectorMode = true;

        playerController.setMouseCaptured(false);
        inspectorController.setEnabled(true);

        Camera* activeCamera = &inspectorCamera;

        bool previousF1State = false;
        bool previousF2State = false;

        // --------------------------------------------------
        // 8. Profiler
        // --------------------------------------------------

        VulkanProfiler profiler(
            config.renderer.showPresentationFps
        );

        std::cout
            << "\n--- Camera Modes ---\n"
            << "F1 - Player camera\n"
            << "F2 - Inspector camera\n"
            << "WASD - Move\n"
            << "Space / Ctrl - Up / Down\n"
            << "Mouse - Look around\n"
            << "Shift - Move faster\n"
            << "Escape - Release / capture mouse\n"
            << "Left click - Recapture mouse\n"
            << "Alt + Left Mouse - Orbit\n"
            << "Alt + Middle Mouse - Pan\n"
            << "Alt + Right Mouse - Dolly\n"
            << "Mouse wheel - Zoom\n"
            << "-----------------------\n";

        const VkClearColorValue clearColor =
        {
            { 0.02f, 0.03f, 0.08f, 1.0f }
        };

        const auto startTime =
            std::chrono::steady_clock::now();

        auto previousFrameTime = startTime;

        // --------------------------------------------------
        // 9. Main loop
        // --------------------------------------------------

        while (engine.isRunning())
        {
            // --------------------------------------------------
            // Delta time
            // --------------------------------------------------

            const auto currentFrameTime =
                std::chrono::steady_clock::now();

            const float deltaTime =
                std::chrono::duration<float>(
                    currentFrameTime - previousFrameTime
                ).count();

            previousFrameTime = currentFrameTime;

            // --------------------------------------------------
            // Camera mode switching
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

            if (f1Down && !previousF1State)
            {
                inspectorMode = false;

                inspectorController.setEnabled(false);
                playerController.setMouseCaptured(true);

                activeCamera = &playerCamera;

                std::cout << "Player camera active.\n";
            }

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

            if (inspectorMode)
                inspectorController.update(deltaTime);
            else
                playerController.update(deltaTime);

            // --------------------------------------------------
            // Begin frame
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
            // Render extent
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
            // GPU timing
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
            // Frame constants
            // --------------------------------------------------

            const auto frameStart =
                std::chrono::steady_clock::now();

            const float elapsedTime =
                std::chrono::duration<float>(
                    frameStart - startTime
                ).count();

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

            frame->writeFrameConstants(frameConstants);

            profiler.recordMatrixGenerationTime(
                elapsedMilliseconds(
                    frameStart,
                    std::chrono::steady_clock::now()
                )
            );

            // --------------------------------------------------
            // Record rendering commands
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

            descriptors.bind(
                cmd,
                graphicsPipeline.getLayout()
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

            // --------------------------------------------------
            // Bind GMesh vertex buffer
            // --------------------------------------------------

            const VkBuffer meshBuffer = meshArena.getHandle();

            const VkBuffer vertexBuffers[] = {
                meshBuffer,
                meshBuffer
            };

            const VkDeviceSize vertexBufferOffsets[] = {
                meshAllocation.offset,
                meshAllocation.offset + meshView.header->attrOffset
            };

            vkCmdBindVertexBuffers(
                cmd,
                0,
                2,
                vertexBuffers,
                vertexBufferOffsets
            );

            // --------------------------------------------------
            // Draw every GMesh submesh
            // --------------------------------------------------

            for (uint32_t i = 0;
                i < meshView.header->submeshCount;
                ++i)
            {
                const gmesh::Submesh& submesh =
                    meshView.submeshes[i];

                const gmesh::Mesh& owningMesh =
                    meshView.meshes[submesh.meshIndex];

                // Each index offset is already relative to
                // the beginning of the GPU data block.
                const VkDeviceSize indexBufferOffset =
                    meshAllocation.offset +
                    submesh.indexOffset;

                const VkIndexType indexType =
                    submesh.indexSize == 2
                    ? VK_INDEX_TYPE_UINT16
                    : VK_INDEX_TYPE_UINT32;

                vkCmdBindIndexBuffer(
                    cmd,
                    meshBuffer,
                    indexBufferOffset,
                    indexType
                );

                // Supply the quantization bounds belonging
                // to this submesh's owning mesh.
                MeshPushConstants pushConstants{};

                pushConstants.frameConstantsAddress =
                    static_cast<uint64_t>(
                        frame->getFrameConstantsDeviceAddress()
                        );

                pushConstants.model = modelMatrix;

                pushConstants.positionMin = glm::vec4(
                    owningMesh.posMin[0],
                    owningMesh.posMin[1],
                    owningMesh.posMin[2],
                    0.0f
                );

                pushConstants.positionExtent = glm::vec4(
                    owningMesh.posExtent[0],
                    owningMesh.posExtent[1],
                    owningMesh.posExtent[2],
                    0.0f
                );

                // Invalid GMesh material indices use the default material.
                uint32_t materialIndex = submesh.material;

                if (materialIndex == gmesh::kInvalidIndex ||
                    materialIndex >= materialManager.getMaterialCount())
                {
                    materialIndex = 0;
                }

                pushConstants.materialIndex = materialIndex;

                vkCmdPushConstants(
                    cmd,
                    graphicsPipeline.getLayout(),
                    VK_SHADER_STAGE_VERTEX_BIT |
                    VK_SHADER_STAGE_FRAGMENT_BIT,
                    0,
                    sizeof(MeshPushConstants),
                    &pushConstants
                );

                // Indices are relative to the owning mesh.
                // baseVertex moves them into the global vertex array.
                vkCmdDrawIndexed(
                    cmd,
                    submesh.indexCount,
                    1,
                    0,
                    static_cast<int32_t>(owningMesh.baseVertex),
                    0
                );
            }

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
            // Submit frame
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
            // Resource lifetime tracking
            // --------------------------------------------------

            const uint64_t lastSubmittedValue =
                queue.getLastSubmittedValue();

            meshArena.markUsed(lastSubmittedValue);
            materialManager.markUsed(lastSubmittedValue);

            const uint64_t completedTimelineValue =
                queue.getCompletedValue();

            descriptors.collectGarbage(
                completedTimelineValue
            );

            context.collectGarbage(
                completedTimelineValue
            );

            profiler.updateWindowTitle(window);
        }

        // --------------------------------------------------
        // Shutdown
        // --------------------------------------------------

        std::cout << "\nRender loop finished.\n";

        std::cout
            << "Last submitted timeline value: "
            << queue.getLastSubmittedValue()
            << '\n';

        std::cout
            << "Completed timeline value: "
            << queue.getCompletedValue()
            << '\n';
    }
    catch (const std::exception& e)
    {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
