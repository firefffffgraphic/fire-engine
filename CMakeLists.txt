
cmake_minimum_required(VERSION 3.22)

project(FireEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)

add_subdirectory(external/vk-bootstrap)

# Vulkan Memory Allocator
find_path(VMA_INCLUDE_DIR
    vk_mem_alloc.h
    HINTS
        "$ENV{VULKAN_SDK}/Include/vma"
        "C:/VulkanSDK/1.4.363.1/Include/vma"
    REQUIRED
)

add_executable(FireEngine
    src/main.cpp

    src/Renderer/VulkanWindow.cpp
    src/Renderer/VulkanContext.cpp
    src/Renderer/VulkanRenderTarget.cpp
    src/Renderer/VulkanCommandPool.cpp
    src/Renderer/VulkanCommandBuffer.cpp
    src/Renderer/VulkanQueue.cpp
    src/Renderer/VulkanReadbackBuffer.cpp
    src/Renderer/VulkanSwapchain.cpp
    src/Renderer/VulkanSync.cpp
    src/Renderer/VulkanPresenter.cpp
    src/Renderer/VulkanFrameData.cpp
    src/Renderer/VulkanTimelineSemaphore.cpp
    src/Renderer/VulkanAllocator.cpp
    src/Renderer/VulkanBuffer.cpp
    src/Renderer/VulkanUploadContext.cpp
    src/Renderer/VulkanGraphicsPipeline.cpp
    src/Renderer/VulkanDescriptors.cpp
    src/Renderer/VulkanBufferArena.cpp
    src/Renderer/VulkanStaticBufferArena.cpp
    src/Renderer/VulkanProfiler.cpp 
    src/FireEngine.cpp
    src/Renderer/Camera.cpp
    src/Renderer/CameraController.cpp
    src/Renderer/InspectorCameraController.cpp
 "src/Renderer/FrameConstants.h")

target_include_directories(FireEngine PRIVATE
    src
    ${VMA_INCLUDE_DIR}
)

target_link_libraries(FireEngine PRIVATE
    Vulkan::Vulkan
    glfw
    vk-bootstrap::vk-bootstrap
)
