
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
#include "Renderer/VulkanBufferPool.h"
#include "Renderer/VulkanUploadContext.h"
#include "Renderer/VulkanUploadQueue.h"
#include "Renderer/VulkanMesh.h"
#include "Renderer/Camera.h"
#include "Renderer/CameraController.h"
#include "Renderer/InspectorCameraController.h"
#include "Renderer/Material.h"
#include "Renderer/VulkanTexture.h"
#include "Renderer/VulkanCubeTexture.h"
#include "Renderer/MaterialManager.h"
#include "Renderer/ImageLoader.h"
#include "Renderer/DDSLoader.h"

#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <iostream>
#include <exception>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <memory>
#include <utility>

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
        config.uploadFramesInFlight = 2;

        FireEngine engine(config);
        engine.initialize();

        VulkanContext& context = engine.getContext();
        VulkanQueue& queue = engine.getGraphicsQueue();
        VulkanWindow& window = engine.getWindow();

        VulkanUploadContext& uploadContext =
            engine.getUploadContext();

        VulkanUploadQueue uploadQueue(
            uploadContext,
            queue
        );

        auto& frames = engine.getFrames();

        std::cout << "FireEngine initialized successfully!\n";

        // --------------------------------------------------
        // 2. Create mesh buffer pool
        // --------------------------------------------------

        constexpr VkDeviceSize MESH_POOL_BLOCK_SIZE =
            64ull * 1024ull * 1024ull;

        VulkanBufferPool meshBufferPool(
            context,
            MESH_POOL_BLOCK_SIZE,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        );

        // --------------------------------------------------
        // 3. Load GMesh into the buffer pool
        // --------------------------------------------------

        VulkanMesh mesh;

        uploadContext.begin();

        if (!mesh.load(
            "assets/models/model.gmesh",
            meshBufferPool,
            uploadContext))
        {
            uploadContext.abort();

            throw std::runtime_error(
                "Failed to load GMesh model."
            );
        }

        const uint64_t meshUploadValue =
            uploadContext.submit();

        queue.waitForValue(meshUploadValue);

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
        // 4. Create descriptors and material buffer pool
        // --------------------------------------------------

        VulkanDescriptors descriptors(context, 4096);

        constexpr VkDeviceSize MATERIAL_POOL_BLOCK_SIZE =
            1024ull * 1024ull;

        VulkanBufferPool materialBufferPool(
            context,
            MATERIAL_POOL_BLOCK_SIZE,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        );

        MaterialManager materialManager(
            materialBufferPool,
            uploadContext,
            queue
        );

        uint32_t requiredMaterialCount = 1;

        for (uint32_t i = 0;
            i < meshView.header->submeshCount;
            ++i)
        {
            const uint32_t index =
                meshView.submeshes[i].material;

            if (index != gmesh::kInvalidIndex)
            {
                requiredMaterialCount =
                    std::max(requiredMaterialCount, index + 1);
            }
        }

        // --------------------------------------------------
        // 5. Create temporary green texture
        // --------------------------------------------------

        const uint8_t greenPixel[] =
        {
            0,
            255,
            0,
            255
        };

        auto greenTexture = std::make_shared<VulkanTexture>(
            context,
            descriptors,
            1,
            1,
            TextureFiltering::Nearest,
            TextureColorSpace::SRGB
        );

        const uint64_t textureUploadValue =
            greenTexture->upload(
                uploadContext,
                greenPixel,
                sizeof(greenPixel)
            );

        queue.waitForValue(textureUploadValue);

        // --------------------------------------------------
        // 6. Load BC7 sRGB base-color texture from DDS
        // --------------------------------------------------

        DDSImage baseColorImage =
            loadDDS("assets/textures/basecolor.dds");

        if (baseColorImage.format != VK_FORMAT_BC7_SRGB_BLOCK)
        {
            throw std::runtime_error(
                "Base-color texture must use BC7 sRGB."
            );
        }

        auto baseColorTexture = std::make_shared<VulkanTexture>(
            context,
            descriptors,
            baseColorImage.width,
            baseColorImage.height,
            baseColorImage.format,
            baseColorImage.mipLevels,
            TextureFiltering::Linear
        );

        const uint64_t baseColorUploadValue =
            baseColorTexture->uploadCompressed(
                uploadContext,
                baseColorImage.pixels.data(),
                baseColorImage.pixels.size(),
                baseColorImage.mipOffsets,
                baseColorImage.mipSizes
            );

        queue.waitForValue(baseColorUploadValue);

        std::cout << "\nBC7 albedo loaded successfully.\n";
        std::cout << "Dimensions: "
            << baseColorImage.width << "x"
            << baseColorImage.height << '\n';
        std::cout << "Mip levels: "
            << baseColorImage.mipLevels << '\n';
        std::cout << "GPU format: BC7 sRGB\n";
        std::cout << "Compressed size: "
            << baseColorImage.pixels.size()
            << " bytes\n";

        // --------------------------------------------------
        // Load BC5 normal map from disk
        // --------------------------------------------------

        DDSImage normalImage =
            loadDDS("assets/textures/normal.dds");

        if (normalImage.format != VK_FORMAT_BC5_UNORM_BLOCK)
        {
            throw std::runtime_error(
                "Normal texture must use BC5 UNORM."
            );
        }

        auto normalTexture = std::make_shared<VulkanTexture>(
            context,
            descriptors,
            normalImage.width,
            normalImage.height,
            normalImage.format,
            normalImage.mipLevels,
            TextureFiltering::Linear
        );

        const uint64_t normalUploadValue =
            normalTexture->uploadCompressed(
                uploadContext,
                normalImage.pixels.data(),
                normalImage.pixels.size(),
                normalImage.mipOffsets,
                normalImage.mipSizes
            );

        queue.waitForValue(normalUploadValue);

        std::cout << "\nBC5 normal map loaded successfully.\n";
        std::cout << "Dimensions: "
            << normalImage.width << "x"
            << normalImage.height << '\n';
        std::cout << "Mip levels: "
            << normalImage.mipLevels << '\n';
        std::cout << "Compressed size: "
            << normalImage.pixels.size() << " bytes\n";

        // --------------------------------------------------
        // 7. Load baked image-based lighting textures
        // --------------------------------------------------

        DDSImage irradianceImage =
            loadDDS("assets/ibl/grasslands_sunset_1k_irradiance.dds");

        DDSImage prefilteredImage =
            loadDDS("assets/ibl/grasslands_sunset_1k_prefiltered.dds");

        DDSImage brdfImage =
            loadDDS("assets/ibl/grasslands_sunset_1k_brdf.dds");

        if (!irradianceImage.isCubemap ||
            irradianceImage.format != VK_FORMAT_R16G16B16A16_SFLOAT ||
            irradianceImage.width != 32 ||
            irradianceImage.mipLevels != 1)
        {
            throw std::runtime_error(
                "Irradiance DDS must be a 32x32 RGBA16F cubemap with one mip."
            );
        }

        if (!prefilteredImage.isCubemap ||
            prefilteredImage.format != VK_FORMAT_R16G16B16A16_SFLOAT ||
            prefilteredImage.width != 256 ||
            prefilteredImage.mipLevels != 9)
        {
            throw std::runtime_error(
                "Prefiltered DDS must be a 256x256 RGBA16F cubemap with nine mips."
            );
        }

        if (brdfImage.isCubemap ||
            brdfImage.format != VK_FORMAT_R16G16_SFLOAT ||
            brdfImage.width != 256 ||
            brdfImage.height != 256 ||
            brdfImage.mipLevels != 1)
        {
            throw std::runtime_error(
                "BRDF DDS must be a 256x256 RG16F 2D texture with one mip."
            );
        }

        VulkanCubeTexture irradianceTexture(
            context,
            irradianceImage.width,
            irradianceImage.mipLevels
        );

        const uint64_t irradianceUploadValue =
            irradianceTexture.upload(
                uploadContext,
                irradianceImage.pixels.data(),
                irradianceImage.pixels.size(),
                irradianceImage.mipOffsets,
                irradianceImage.mipSizes
            );

        queue.waitForValue(irradianceUploadValue);

        VulkanCubeTexture prefilteredTexture(
            context,
            prefilteredImage.width,
            prefilteredImage.mipLevels
        );

        const uint64_t prefilteredUploadValue =
            prefilteredTexture.upload(
                uploadContext,
                prefilteredImage.pixels.data(),
                prefilteredImage.pixels.size(),
                prefilteredImage.mipOffsets,
                prefilteredImage.mipSizes
            );

        queue.waitForValue(prefilteredUploadValue);

        VulkanTexture brdfLUTTexture(
            context,
            descriptors,
            brdfImage.width,
            brdfImage.height,
            brdfImage.format,
            brdfImage.mipLevels,
            TextureFiltering::Linear
        );

        const uint64_t brdfUploadValue =
            brdfLUTTexture.uploadUncompressed(
                uploadContext,
                brdfImage.pixels.data(),
                brdfImage.pixels.size(),
                brdfImage.mipOffsets,
                brdfImage.mipSizes
            );

        queue.waitForValue(brdfUploadValue);

        descriptors.setIBLTextures(
            irradianceTexture.getImageView(),
            irradianceTexture.getSampler(),
            prefilteredTexture.getImageView(),
            prefilteredTexture.getSampler(),
            brdfLUTTexture.getImageView(),
            brdfLUTTexture.getSampler()
        );

        std::cout << "\nIBL textures loaded successfully.\n";
        std::cout << "Irradiance: 32x32 RGBA16F cubemap\n";
        std::cout << "Prefiltered: 256x256 RGBA16F cubemap, 9 mips\n";
        std::cout << "BRDF LUT: 256x256 RG16F\n";

        // --------------------------------------------------
        // 8. Create materials
        // --------------------------------------------------

        for (uint32_t i = 0; i < requiredMaterialCount; ++i)
        {
            Material material;

            material.baseColorFactor = glm::vec4(1.0f);
            material.baseColorTexture = baseColorTexture;

            material.baseColorUV = false;

            material.normalTexture = normalTexture;
            material.normalScale = 1.0f;

            material.roughnessFactor = 0.5f;
            material.metallicFactor = 0.0f;

            materialManager.addMaterial(std::move(material));
        }

        materialManager.upload(uploadQueue);

        // --------------------------------------------------
        // Test 1: Failed processing preserves pending uploads
        // --------------------------------------------------

        const uint32_t pendingBeforeFailure =
            uploadQueue.getPendingUploadCount();

        if (pendingBeforeFailure == 0 ||
            !materialManager.hasQueuedUpload() ||
            !materialManager.hasPendingUploads())
        {
            throw std::runtime_error(
                "Initial material upload was not queued correctly."
            );
        }

        // Deliberately make processUploads() reject the operation.
        // It must not consume the pending upload jobs.
        uploadContext.begin();

        bool processingRejected = false;

        try
        {
            uploadQueue.processUploads();
        }
        catch (const std::exception&)
        {
            processingRejected = true;
        }

        if (uploadContext.isRecording())
            uploadContext.abort();

        if (!processingRejected)
        {
            throw std::runtime_error(
                "Upload queue accepted processing while the upload context was already recording."
            );
        }

        if (uploadQueue.getPendingUploadCount() != pendingBeforeFailure)
        {
            throw std::runtime_error(
                "Upload queue lost jobs after failed processing."
            );
        }

        if (!materialManager.hasQueuedUpload() ||
            !materialManager.hasPendingUploads())
        {
            throw std::runtime_error(
                "MaterialManager lost its pending state after failed processing."
            );
        }

        std::cout
            << "[PASS] Failed processing preserved pending uploads.\n";

        // --------------------------------------------------
        // Test 2: Retry the upload successfully
        // --------------------------------------------------

        const uint64_t materialUploadValue =
            uploadQueue.processUploads();

        if (materialUploadValue == 0)
        {
            throw std::runtime_error(
                "Material upload retry did not submit anything."
            );
        }

        materialManager.onUploadsSubmitted(materialUploadValue);

        if (materialManager.hasQueuedUpload() ||
            materialManager.hasPendingUploads())
        {
            throw std::runtime_error(
                "MaterialManager did not clear its state after successful submission."
            );
        }

        if (uploadQueue.hasPendingUploads())
        {
            throw std::runtime_error(
                "Upload queue still contains jobs after successful submission."
            );
        }

        std::cout
            << "[PASS] Initial material upload and acknowledgement.\n";

        descriptors.setMaterialBuffer(
            materialManager.getDescriptorInfo()
        );

        // --------------------------------------------------
        // 9. Create graphics pipeline variants
        // --------------------------------------------------

        constexpr bool ENABLE_UV1_PIPELINE = false;

        VulkanGraphicsPipeline graphicsPipeline(
            context,
            frames[0]->getRenderTarget().getColorFormat(),
            frames[0]->getRenderTarget().getDepthFormat(),
            descriptors.getLayout(),
            "shaders/compiled/model_uv0.vert.spv",
            "shaders/compiled/model.frag.spv",
            ENABLE_UV1_PIPELINE,
            "shaders/compiled/model_uv1.vert.spv"
        );

        std::cout << "GMesh pipeline created.\n";
        std::cout << "UV1 pipeline variant: "
            << (graphicsPipeline.hasUV1Variant() ? "enabled" : "disabled")
            << '\n';

        // --------------------------------------------------
        // 10. Model transform
        // --------------------------------------------------

        const glm::mat4 modelMatrix =
            mesh.getDefaultModelMatrix();

        // --------------------------------------------------
        // 11. Create cameras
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
        // 12. Profiler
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
            << "M - Toggle material tint\n"
            << "-----------------------\n";

        const VkClearColorValue clearColor =
        {
            { 0.02f, 0.03f, 0.08f, 1.0f }
        };

        const auto startTime =
            std::chrono::steady_clock::now();

        auto previousFrameTime = startTime;

        // --------------------------------------------------
        // 13. Main loop
        // --------------------------------------------------

        bool previousMState = false;
        bool materialTintEnabled = false;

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
            // Runtime material update test (M)
            // --------------------------------------------------

            const bool mDown =
                glfwGetKey(
                    window.getHandle(),
                    GLFW_KEY_M
                ) == GLFW_PRESS;

            if (mDown && !previousMState)
            {
                materialTintEnabled = !materialTintEnabled;

                Material updatedMaterial =
                    materialManager.getMaterial(0);

                updatedMaterial.baseColorFactor =
                    materialTintEnabled
                    ? glm::vec4(1.0f, 0.2f, 0.2f, 1.0f)
                    : glm::vec4(1.0f);

                materialManager.updateMaterial(
                    0,
                    std::move(updatedMaterial)
                );

                materialManager.enqueuePendingUploads(
                    uploadQueue
                );

                const uint64_t materialUpdateValue =
                    uploadQueue.processUploads();

                if (materialUpdateValue == 0)
                {
                    throw std::runtime_error(
                        "Runtime material update was not submitted."
                    );
                }

                materialManager.onUploadsSubmitted(materialUpdateValue);

                if (materialManager.hasQueuedUpload() ||
                    materialManager.hasPendingUploads() ||
                    uploadQueue.hasPendingUploads())
                {
                    throw std::runtime_error(
                        "Runtime material update was not fully acknowledged."
                    );
                }

                std::cout
                    << "[PASS] Runtime material update submitted. Timeline: "
                    << materialUpdateValue
                    << '\n';
            }

            previousMState = mDown;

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
            // GPU timing and resource collection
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

            descriptors.bind(
                cmd,
                graphicsPipeline.getLayout()
            );

            // --------------------------------------------------
            // Viewport and scissor
            // --------------------------------------------------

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
            // Draw every GMesh submesh
            // --------------------------------------------------

            const VkBuffer meshBuffer =
                meshBufferPool.getBuffer(meshAllocation);

            VkPipeline lastBoundPipeline = VK_NULL_HANDLE;

            for (uint32_t i = 0;
                i < meshView.header->submeshCount;
                ++i)
            {
                const gmesh::Submesh& submesh =
                    meshView.submeshes[i];

                const gmesh::Mesh& owningMesh =
                    meshView.meshes[submesh.meshIndex];

                // Resolve material.
                uint32_t materialIndex = submesh.material;

                if (materialIndex == gmesh::kInvalidIndex ||
                    materialIndex >= materialManager.getMaterialCount())
                {
                    materialIndex = 0;
                }

                const Material& material =
                    materialManager.getMaterial(materialIndex);

                const bool usesUV1 =
                    material.baseColorUV ||
                    material.normalUV ||
                    material.metallicRoughnessUV ||
                    material.occlusionUV ||
                    material.emissiveUV;

                if (usesUV1 && !graphicsPipeline.hasUV1Variant())
                {
                    throw std::runtime_error(
                        "A material requires UV1, but the UV1 pipeline variant is disabled."
                    );
                }

                // Select pipeline.
                const VkPipeline selectedPipeline =
                    usesUV1
                    ? graphicsPipeline.getUV1Handle()
                    : graphicsPipeline.getHandle();

                if (selectedPipeline != lastBoundPipeline)
                {
                    vkCmdBindPipeline(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        selectedPipeline
                    );

                    lastBoundPipeline = selectedPipeline;
                }

                // Vertex buffers.
                const VkBuffer vertexBuffers[4] =
                {
                    meshBuffer,
                    meshBuffer,
                    meshBuffer,
                    meshBuffer
                };

                const VkDeviceSize vertexBufferOffsets[4] =
                {
                    meshAllocation.offset +
                        static_cast<VkDeviceSize>(owningMesh.baseVertex) *
                        sizeof(gmesh::Position),

                    meshAllocation.offset +
                        meshView.header->attrOffset +
                        static_cast<VkDeviceSize>(owningMesh.baseVertex) *
                        sizeof(gmesh::Attribute),

                    meshAllocation.offset +
                        gmesh::getUVOffsetOrUV0(owningMesh, 0),

                    meshAllocation.offset +
                        gmesh::getUVOffsetOrUV0(owningMesh, 1)
                };

                vkCmdBindVertexBuffers(
                    cmd,
                    0,
                    usesUV1 ? 4u : 3u,
                    vertexBuffers,
                    vertexBufferOffsets
                );

                // Index buffer.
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

                // Push constants.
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

                vkCmdDrawIndexed(
                    cmd,
                    submesh.indexCount,
                    1,
                    0,
                    0,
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

            meshBufferPool.markUsed(meshAllocation, lastSubmittedValue);
            materialManager.markUsed(lastSubmittedValue);

            irradianceTexture.markUsed(lastSubmittedValue);
            prefilteredTexture.markUsed(lastSubmittedValue);
            brdfLUTTexture.markUsed(lastSubmittedValue);

            // --------------------------------------------------
            // Collect completed GPU resources
            // --------------------------------------------------

            const uint64_t completedTimelineValue =
                queue.getCompletedValue();

            meshBufferPool.collect(
                completedTimelineValue
            );

            materialBufferPool.collect(
                completedTimelineValue
            );

            descriptors.collectGarbage(
                completedTimelineValue
            );

            context.collectGarbage(
                completedTimelineValue
            );

            profiler.updateWindowTitle(window);
        }

        // --------------------------------------------------
        // 14. Shutdown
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
