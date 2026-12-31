#pragma once
#include "renderer.hpp"

struct Player: Renderer {
    using Renderer::Renderer;
    bool verify=false, resize=true, paused=false, reset=true, half=false, slow=false;
    u32 frame=0, hold=0, shown=0;
    VkExtent2D extent{};
    VkSwapchainKHR chain{};
    VkRenderPass pass{};
    VkPipeline pipeline{};
    Image depth;
    Buffer readback;
    std::ofstream history;
    struct Target {
        VkImage image{};
        VkImageView view{};
        VkFramebuffer fb{};
        VkSemaphore ready{};
    };
    std::vector<Target> images;

    void dropChain() {
        if (!chain) return;
        VK(vkDeviceWaitIdle(device));
        for (auto& t:images) {
            vkDestroyFramebuffer(device,t.fb,nullptr);
            vkDestroyImageView(device,t.view,nullptr);
            vkDestroySemaphore(device,t.ready,nullptr);
        }
        images.clear();
        release(depth);
        if (verify) release(readback);
        vkDestroyPipeline(device,pipeline,nullptr);
        vkDestroyRenderPass(device,pass,nullptr);
        vkDestroySwapchainKHR(device,chain,nullptr);
        chain={};
    }

    void createPass(VkFormat format) {
        VkAttachmentDescription attachments[2]{};
        for (auto& a:attachments) {
            a.samples=VK_SAMPLE_COUNT_1_BIT;
            a.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
        }
        VkAttachmentReference color{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference z{1,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        attachments[0].format=format; attachments[0].finalLayout=color.layout;
        attachments[1].format=VK_FORMAT_D32_SFLOAT; attachments[1].finalLayout=z.layout;
        VkSubpassDescription sub{};
        sub.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount=1; sub.pColorAttachments=&color; sub.pDepthStencilAttachment=&z;
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        info.attachmentCount=2; info.pAttachments=attachments; info.subpassCount=1; info.pSubpasses=&sub;
        // The swapchain acquire waits at color output. Include the automatic
        // render-pass layout transition in that execution dependency.
        VkSubpassDependency acquire{};
        acquire.srcSubpass=VK_SUBPASS_EXTERNAL;
        acquire.srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        acquire.dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        acquire.dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        info.dependencyCount=1; info.pDependencies=&acquire;
        VK(vkCreateRenderPass(device,&info,nullptr,&pass));
        pipeline=makePipeline(pass);
    }

    bool recreate() {
        VkSurfaceCapabilitiesKHR caps;
        VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu,surface,&caps));
        extent=caps.currentExtent;
        if (!extent.width || !extent.height) return false;
        dropChain();
        u32 n;
        VK(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu,surface,&n,nullptr));
        std::vector<VkSurfaceFormatKHR> formats(n);
        VK(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu,surface,&n,formats.data()));
        VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        ci.surface=surface;
        for (auto f:formats) if (f.format==VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace==VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            ci.imageFormat=f.format; ci.imageColorSpace=f.colorSpace;
        }
        require(ci.imageFormat!=VK_FORMAT_UNDEFINED,"Missing BGRA8 swapchain support");
        ci.minImageCount=caps.minImageCount+1;
        if (caps.maxImageCount) ci.minImageCount=std::min(ci.minImageCount,caps.maxImageCount);
        ci.imageExtent=extent; ci.imageArrayLayers=1;
        ci.imageUsage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (verify) ci.imageUsage|=VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        require((caps.supportedUsageFlags&ci.imageUsage)==ci.imageUsage,"Missing swapchain usage");
        ci.preTransform=caps.currentTransform; ci.compositeAlpha=VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        ci.presentMode=VK_PRESENT_MODE_FIFO_KHR; ci.clipped=!verify;
        VK(vkCreateSwapchainKHR(device,&ci,nullptr,&chain));
        createPass(ci.imageFormat);
        depth=image(extent.width,extent.height,VK_FORMAT_D32_SFLOAT,VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,VK_IMAGE_ASPECT_DEPTH_BIT);
        if (verify) readback=buffer(size_t(extent.width)*extent.height*4,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VK(vkGetSwapchainImagesKHR(device,chain,&n,nullptr));
        std::vector<VkImage> handles(n);
        VK(vkGetSwapchainImagesKHR(device,chain,&n,handles.data()));
        images.resize(n);
        for (u32 i=0;i<n;++i) {
            auto& t=images[i];
            t.image=handles[i]; t.ready=semaphore();
            t.view=view(t.image,ci.imageFormat,VK_IMAGE_ASPECT_COLOR_BIT);
            VkImageView views[]={t.view,depth.view};
            VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb.renderPass=pass; fb.attachmentCount=2; fb.pAttachments=views;
            fb.width=extent.width; fb.height=extent.height; fb.layers=1;
            VK(vkCreateFramebuffer(device,&fb,nullptr,&t.fb));
        }
        trace<<"SWAPCHAIN|"<<extent.width<<"|"<<extent.height<<"|"<<n<<std::endl;
        resize=false;
        return true;
    }

    void render() {
        if (resize && !recreate()) return;
        u32 idx;
        auto r=vkAcquireNextImageKHR(device,chain,UINT64_MAX,acquired,VK_NULL_HANDLE,&idx);
        if (r==VK_ERROR_OUT_OF_DATE_KHR) { resize=true; return; }
        if (r==VK_SUBOPTIMAL_KHR) resize=true;
        else VK(r);
        auto& t=images[idx];
        bool sample=reset || !paused;
        if (sample) half=!reset && slow && !half;
        bool step=sample && !half;
        if (reset) { frame=hold=0; reset=false; }
        else if (step && frame+1<scene.frames) ++frame;
        else if (step && ++hold>=60) frame=hold=0;
        scene.update(frame,reinterpret_cast<Vertex*>(vertices.data),*reinterpret_cast<Bone*>(camera.data),
                   float(extent.width)/extent.height,step);
        begin();
        if (step) simulate(std::min(frame+hold,599u));
        if (scene.animated && sample) animate(frame,scene.frames,half);
        draw(pass,pipeline,t.fb,extent);
        u32 sampleId=scene.animated?shown/2:shown;
        bool snap=verify && !half && (sampleId==0 || sampleId==180 || sampleId==400);
        if (verify && sample) {
            VkMemoryBarrier stateRead{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            stateRead.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            stateRead.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,
                                 1,&stateRead,0,nullptr,0,nullptr);
        }
        if (snap) {
            transition(t.image,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
            copy.imageExtent={extent.width,extent.height,1};
            vkCmdCopyImageToBuffer(cmd,t.image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,readback.handle,1,&copy);
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; host.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&host,0,nullptr,0,nullptr);
        }
        transition(t.image,snap?VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,snap?VK_PIPELINE_STAGE_TRANSFER_BIT:VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,snap?VK_ACCESS_TRANSFER_READ_BIT:VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,0);
        submit(t.ready);
        if (verify && step) history.write(reinterpret_cast<char*>(simulation.data+scene.offsets[0]),96000);
        if (verify && scene.animated) auditAnimation(shown);
        VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        info.waitSemaphoreCount=1; info.pWaitSemaphores=&t.ready;
        info.swapchainCount=1; info.pSwapchains=&chain; info.pImageIndices=&idx;
        r=vkQueuePresentKHR(queue,&info);
        if (r==VK_ERROR_OUT_OF_DATE_KHR || r==VK_SUBOPTIMAL_KHR) resize=true;
        else VK(r);
        if (snap) {
            auto label="frame-"+std::to_string(shown);
            std::ofstream file(label+".bgra",std::ios::binary);
            file.write(reinterpret_cast<char*>(readback.data),size_t(extent.width)*extent.height*4);
            trace<<"SNAP|"<<label<<"|"<<extent.width<<"|"<<extent.height<<std::endl;
        }
        ++shown;
    }
};
