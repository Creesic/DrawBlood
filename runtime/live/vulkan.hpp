#pragma once
#define WIN32_LEAN_AND_MEAN
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>
#include "scene.hpp"

inline std::ofstream trace("viewer.log");
inline void vkCheck(VkResult result, const char* op) {
    if (result!=VK_SUCCESS) throw std::runtime_error(std::string(op)+" returned "+std::to_string(result));
}
#define VK(call) vkCheck((call), #call)
inline VKAPI_ATTR VkBool32 VKAPI_CALL diagnostic(VkDebugUtilsMessageSeverityFlagBitsEXT,
        VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* msg, void*) {
    trace<<"ISSUE|"<<msg->pMessage<<std::endl;
    return VK_FALSE;
}

struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory mem{};
    uint8_t* data{};
};
struct Image {
    VkImage handle{};
    VkDeviceMemory mem{};
    VkImageView view{};
};
struct Vulkan {
    VkInstance instance{};
    VkDebugUtilsMessengerEXT debug{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice gpu{};
    VkDevice device{};
    VkQueue queue{};
    u32 family=UINT32_MAX;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkSemaphore acquired{};
    VkDescriptorPool descriptors{};
    VkSampler sampler{};

    void init(HWND window, bool verify) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="DrawBlood Buddy";
        app.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo=&app;
        const char* exts[]={"VK_KHR_surface","VK_KHR_win32_surface","VK_EXT_debug_utils","VK_EXT_validation_features"};
        info.ppEnabledExtensionNames=exts;
        info.enabledExtensionCount=verify?4:2;
        VkValidationFeatureEnableEXT sync=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
        VkValidationFeaturesEXT features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
        features.enabledValidationFeatureCount=1;
        features.pEnabledValidationFeatures=&sync;
        const char* layer="VK_LAYER_KHRONOS_validation";
        if (verify) { info.enabledLayerCount=1; info.ppEnabledLayerNames=&layer; info.pNext=&features; }
        VK(vkCreateInstance(&info,nullptr,&instance));
        if (verify) {
            VkDebugUtilsMessengerCreateInfoEXT create{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            create.messageSeverity=VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            create.messageType=VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            create.pfnUserCallback=diagnostic;
            auto make=(PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance,"vkCreateDebugUtilsMessengerEXT");
            require(make!=nullptr,"Missing validation callback");
            VK(make(instance,&create,nullptr,&debug));
            trace<<"VALIDATION|sync"<<std::endl;
        }
        VkWin32SurfaceCreateInfoKHR surfaceInfo{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
        surfaceInfo.hwnd=window; surfaceInfo.hinstance=GetModuleHandleW(nullptr);
        VK(vkCreateWin32SurfaceKHR(instance,&surfaceInfo,nullptr,&surface));
        u32 count=0;
        VK(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        VK(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for (auto candidate:devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(candidate,&p);
            if (p.vendorID!=0x10de || p.deviceID!=0x2684 || p.apiVersion<VK_API_VERSION_1_2) continue;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&count,nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&count,families.data());
            for (u32 i=0;i<count;++i) {
                constexpr u32 wanted=VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT;
                VkBool32 present=0;
                VK(vkGetPhysicalDeviceSurfaceSupportKHR(candidate,i,surface,&present));
                if (present && (families[i].queueFlags&wanted)==wanted) {
                    gpu=candidate; family=i;
                    trace<<"GPU|"<<p.deviceName<<"|"<<p.driverVersion<<"|queue "<<family<<std::endl;
                    break;
                }
            }
            if (gpu) break;
        }
        require(gpu,"RTX 4090 with graphics, compute and presentation required");
        float priority=1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex=family; q.queueCount=1; q.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        const char* ext="VK_KHR_swapchain";
        dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&q;
        dc.enabledExtensionCount=1; dc.ppEnabledExtensionNames=&ext;
        VK(vkCreateDevice(gpu,&dc,nullptr,&device));
        vkGetDeviceQueue(device,family,0,&queue);
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex=family; pc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK(vkCreateCommandPool(device,&pc,nullptr,&pool));
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool=pool; alloc.commandBufferCount=1;
        VK(vkAllocateCommandBuffers(device,&alloc,&cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(device,&fc,nullptr,&fence));
        acquired=semaphore();
        VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,32},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,12},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,2},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,16},{VK_DESCRIPTOR_TYPE_SAMPLER,16}};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets=32; dp.poolSizeCount=5; dp.pPoolSizes=sizes;
        VK(vkCreateDescriptorPool(device,&dp,nullptr,&descriptors));
        VkSamplerCreateInfo samp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samp.magFilter=samp.minFilter=VK_FILTER_LINEAR;
        VK(vkCreateSampler(device,&samp,nullptr,&sampler));
    }

    VkSemaphore semaphore() {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem;
        VK(vkCreateSemaphore(device,&si,nullptr,&sem));
        return sem;
    }

    VkDeviceMemory allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags) {
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(gpu,&props);
        for (u32 i=0;i<props.memoryTypeCount;++i) {
            if ((req.memoryTypeBits&(1u<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags) {
                VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                a.memoryTypeIndex=i; a.allocationSize=req.size;
                VkDeviceMemory mem;
                VK(vkAllocateMemory(device,&a,nullptr,&mem));
                return mem;
            }
        }
        throw std::runtime_error("No compatible Vulkan memory");
    }

    Buffer buffer(size_t size,VkBufferUsageFlags usage,bool local=false) {
        Buffer b;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size=size; ci.usage=usage;
        VK(vkCreateBuffer(device,&ci,nullptr,&b.handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device,b.handle,&req);
        b.mem=allocate(req,local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT :
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK(vkBindBufferMemory(device,b.handle,b.mem,0));
        if (local) return b;
        void* mapped;
        VK(vkMapMemory(device,b.mem,0,size,0,&mapped));
        b.data=static_cast<uint8_t*>(mapped);
        return b;
    }

    VkImageView view(VkImage img,VkFormat format,VkImageAspectFlags aspect) {
        VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ci.image=img; ci.viewType=VK_IMAGE_VIEW_TYPE_2D; ci.format=format;
        ci.subresourceRange={aspect,0,1,0,1};
        VkImageView out;
        VK(vkCreateImageView(device,&ci,nullptr,&out));
        return out;
    }

    Image image(u32 w,u32 h,VkFormat format,VkImageUsageFlags usage,VkImageAspectFlags aspect) {
        Image out;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType=VK_IMAGE_TYPE_2D; ci.extent={w,h,1}; ci.mipLevels=ci.arrayLayers=1;
        ci.samples=VK_SAMPLE_COUNT_1_BIT; ci.format=format; ci.usage=usage;
        VK(vkCreateImage(device,&ci,nullptr,&out.handle));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device,out.handle,&req);
        out.mem=allocate(req,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK(vkBindImageMemory(device,out.handle,out.mem,0));
        out.view=view(out.handle,format,aspect);
        return out;
    }

    void transition(VkImage img,VkImageLayout from,VkImageLayout to,VkPipelineStageFlags src,VkPipelineStageFlags dst,
                    VkAccessFlags before,VkAccessFlags after) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout=from; b.newLayout=to; b.image=img; b.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        b.srcAccessMask=before; b.dstAccessMask=after;
        b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(cmd,src,dst,0,0,nullptr,0,nullptr,1,&b);
    }

    void begin() {
        VK(vkResetCommandBuffer(cmd,0));
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkBeginCommandBuffer(cmd,&info));
    }

    void submit(VkSemaphore done={}) {
        VK(vkEndCommandBuffer(cmd));
        VkPipelineStageFlags wait=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount=1; info.pCommandBuffers=&cmd;
        if (done) {
            info.waitSemaphoreCount=info.signalSemaphoreCount=1;
            info.pWaitSemaphores=&acquired; info.pWaitDstStageMask=&wait; info.pSignalSemaphores=&done;
        }
        VK(vkQueueSubmit(queue,1,&info,fence));
        // One frame in flight keeps the mapped pose and depth target reusable.
        VK(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
        VK(vkResetFences(device,1,&fence));
    }

    VkShaderModule shader(const std::string& name) {
        auto words=readFile<u32>(name+".spv");
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize=words.size()*4; ci.pCode=words.data();
        VkShaderModule module;
        VK(vkCreateShaderModule(device,&ci,nullptr,&module));
        return module;
    }

    VkDescriptorSetLayout schema(std::vector<VkDescriptorType> types, VkShaderStageFlags stage) {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (auto ty:types) bindings.push_back({u32(bindings.size()),ty,1,stage,nullptr});
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount=u32(bindings.size()); info.pBindings=bindings.data();
        VkDescriptorSetLayout result;
        VK(vkCreateDescriptorSetLayout(device,&info,nullptr,&result));
        return result;
    }

    VkDescriptorSet bindSet(VkDescriptorSetLayout layout) {
        VkDescriptorSetAllocateInfo a{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        a.descriptorPool=descriptors; a.descriptorSetCount=1; a.pSetLayouts=&layout;
        VkDescriptorSet out;
        VK(vkAllocateDescriptorSets(device,&a,&out));
        return out;
    }

    VkPipelineLayout layout(std::vector<VkDescriptorSetLayout> sets) {
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount=u32(sets.size()); info.pSetLayouts=sets.data();
        VkPipelineLayout out;
        VK(vkCreatePipelineLayout(device,&info,nullptr,&out));
        return out;
    }

    void release(Buffer& b) {
        if (b.data) vkUnmapMemory(device,b.mem);
        vkDestroyBuffer(device,b.handle,nullptr);
        vkFreeMemory(device,b.mem,nullptr);
        b={};
    }
    void release(Image& i) {
        vkDestroyImageView(device,i.view,nullptr);
        vkDestroyImage(device,i.handle,nullptr);
        vkFreeMemory(device,i.mem,nullptr);
        i={};
    }
    void closeDevice() {
        vkDestroyDescriptorPool(device,descriptors,nullptr);
        vkDestroySampler(device,sampler,nullptr);
        vkDestroyFence(device,fence,nullptr);
        vkDestroySemaphore(device,acquired,nullptr);
        vkDestroyCommandPool(device,pool,nullptr);
        vkDestroyDevice(device,nullptr);
        vkDestroySurfaceKHR(instance,surface,nullptr);
        if (debug) {
            auto destroy=(PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance,"vkDestroyDebugUtilsMessengerEXT");
            destroy(instance,debug,nullptr);
        }
        vkDestroyInstance(instance,nullptr);
    }
};
