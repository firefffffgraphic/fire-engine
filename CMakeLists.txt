
cmake_minimum_required(VERSION 3.22)

project(FireEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Dependencies
find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)

add_subdirectory(external/vk-bootstrap)

# Vulkan Memory Allocator
find_path(VMA_INCLUDE_DIR
    NAMES vk_mem_alloc.h
    HINTS
        "$ENV{VULKAN_SDK}/Include/vma"
        "C:/VulkanSDK/1.4.363.1/Include/vma"
    REQUIRED
)

# stb_image
find_path(STB_IMAGE_INCLUDE_DIR
    NAMES stb_image.h
    PATH_SUFFIXES stb
    REQUIRED
)

# Executable
add_executable(FireEngine
    src/main.cpp
    src/FireEngine.cpp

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
    src/Renderer/VulkanTexture.cpp
    src/Renderer/VulkanSampler.cpp
    src/Renderer/VulkanBufferArena.cpp
    src/Renderer/VulkanStaticBufferArena.cpp
    src/Renderer/VulkanProfiler.cpp

    src/Renderer/Camera.cpp
    src/Renderer/CameraController.cpp
    src/Renderer/InspectorCameraController.cpp

    src/Renderer/MaterialManager.cpp
    src/Renderer/ImageLoader.cpp
    src/Renderer/DDSLoader.cpp
    src/Renderer/VulkanCubeTexture.cpp
    src/Renderer/VulkanBufferPool.cpp
    src/Renderer/VulkanUploadQueue.cpp
)

# Include directories
target_include_directories(FireEngine PRIVATE
    src
    ${VMA_INCLUDE_DIR}
    ${STB_IMAGE_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/external/gmesh
)

# Link libraries
target_link_libraries(FireEngine PRIVATE
    Vulkan::Vulkan
    glfw
    vk-bootstrap::vk-bootstrap
)

# Copy shaders into the build directory
add_custom_target(CopyShaders ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/shaders"
        "${CMAKE_BINARY_DIR}/shaders"
    COMMENT "Copying shaders to build directory"
)

# Copy assets into the build directory
if(EXISTS "${CMAKE_SOURCE_DIR}/assets")
    add_custom_target(CopyAssets ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/assets"
            "${CMAKE_BINARY_DIR}/assets"
    COMMENT "Copying assets to build directory"
    )
endif()
