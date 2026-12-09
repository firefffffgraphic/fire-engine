#pragma once

#include <vk_mem_alloc.h>

class VulkanContext;

class VulkanAllocator
{
public:
    explicit VulkanAllocator(VulkanContext& context);
    ~VulkanAllocator();

    VulkanAllocator(const VulkanAllocator&) = delete;
    VulkanAllocator& operator=(const VulkanAllocator&) = delete;

    VmaAllocator getHandle() const;

private:
    VmaAllocator allocator = VK_NULL_HANDLE;
};