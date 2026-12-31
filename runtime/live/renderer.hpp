#pragma once
#include "animation.hpp"

// A single graphics/compute queue owns the particle buffers. No history
// frames or CPU-generated displacement stream are needed by the player.
struct Renderer: Animation {
    Scene& scene;
    Buffer simulation, vertices, indices, camera;
    Stage solver[4];
    VkDescriptorSetLayout materialSchema{}, stateSchema{};
    VkPipelineLayout drawLayout{};
    VkDescriptorSet state{};
    struct Material { Image image; VkDescriptorSet set; u32 first,count; };
    std::array<Material,Scene::materials+2> materials{};
    explicit Renderer(Scene& s):scene(s) {}

    void bindBuffer(VkDescriptorSet set,u32 binding,int slot) {
        constexpr size_t sizes[]={96000,48000,168000,96000,96000,96000,16};
        VkDescriptorBufferInfo range{simulation.handle,scene.offsets[slot],sizes[slot]};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet=set; w.dstBinding=binding; w.descriptorCount=1; w.pBufferInfo=&range;
        w.descriptorType=slot==6?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vkUpdateDescriptorSets(device,1,&w,0,nullptr);
    }

    void setupSolver() {
        simulation=buffer(scene.initial.size(),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        const char* names[]={"buddy_predict","buddy_gather","buddy_seat","buddy_velocity"};
        for (int i=0;i<4;++i) {
            auto& stage=solver[i];
            auto& slots=scene.slots[i];
            std::vector<VkDescriptorType> types(slots.size(),VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            types.back()=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            stage.schema=schema(types,VK_SHADER_STAGE_COMPUTE_BIT);
            stage.set=bindSet(stage.schema);
            for (u32 j=0;j<slots.size();++j) bindBuffer(stage.set,j,slots[j]);
            stage.layout=layout({stage.schema});
            auto module=shader(names[i]);
            VkComputePipelineCreateInfo pipe{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipe.layout=stage.layout;
            pipe.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,module,names[i]};
            VK(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pipe,nullptr,&stage.pipeline));
            vkDestroyShaderModule(device,module,nullptr);
        }
        stateSchema=schema({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},VK_SHADER_STAGE_VERTEX_BIT);
        state=bindSet(stateSchema);
        bindBuffer(state,0,0);
        materialSchema=schema({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,VK_DESCRIPTOR_TYPE_SAMPLER},VK_SHADER_STAGE_FRAGMENT_BIT);
        drawLayout=layout({materialSchema,stateSchema});
    }

    void simulate(u32 frame) {
        if (!frame) memcpy(simulation.data,scene.initial.data(),scene.initial.size());
        memcpy(simulation.data+scene.offsets[1],scene.drives.data()+frame*48000,48000);
        for (auto& stage:solver) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,stage.pipeline);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,stage.layout,0,1,&stage.set,0,nullptr);
            vkCmdDispatch(cmd,47,1,1);
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);
        }
    }

    void upload(Material& mat,Size size,const Bytes& pixels) {
        auto staging=buffer(pixels.size(),VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        memcpy(staging.data,pixels.data(),pixels.size());
        mat.image=image(size.w,size.h,VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,VK_IMAGE_ASPECT_COLOR_BIT);
        auto tex=mat.image.handle;
        begin();
        transition(tex,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
        copy.imageExtent={size.w,size.h,1};
        vkCmdCopyBufferToImage(cmd,staging.handle,tex,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
        transition(tex,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
        submit();
        release(staging);
        mat.set=bindSet(materialSchema);
        VkDescriptorImageInfo info{sampler,mat.image.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet=mat.set; w.descriptorCount=1; w.pImageInfo=&info;
        w.descriptorType=VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        vkUpdateDescriptorSets(device,1,&w,0,nullptr);
        w.dstBinding=1; w.descriptorType=VK_DESCRIPTOR_TYPE_SAMPLER;
        vkUpdateDescriptorSets(device,1,&w,0,nullptr);
    }

    void setupMesh(const fs::path& folder,bool verify) {
        vertices=buffer(sizeof(Vertex)*(Scene::N+Scene::extra),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        auto* data=reinterpret_cast<Vertex*>(vertices.data);
        scene.attributes(data);
        scene.stage(data);
        if (scene.animated) setupAnimation(scene,data,verify);
        camera=buffer(sizeof(Bone),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        std::vector<u32> ids;
        for (u32 i=0;i<Scene::materials;++i) {
            Material& m=materials[i];
            auto& batch=scene.batches[i];
            m.first=u32(ids.size()); m.count=u32(batch.size());
            ids.insert(ids.end(),batch.begin(),batch.end());
            Size sz=scene.sizes[i];
            upload(m,sz,readFile<uint8_t>(folder/("texture-"+std::to_string(i)+".rgba"),4*sz.w*sz.h));
        }
        for (int i=0;i<2;++i) {
            Material& m=materials[Scene::materials+i];
            m.first=u32(ids.size()); m.count=i?12:6;
            for (u32 face=i;face<(i?3u:1u);++face)
                for (u32 idx:{0,1,2,0,2,3}) ids.push_back(Scene::N+4*face+idx);
            Size sz{1024,1024};
            upload(m,sz,readFile<uint8_t>(i?"ledge.rgba":"sky.rgba",sz.w*sz.h*4));
        }
        indices=buffer(ids.size()*4,VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        memcpy(indices.data,ids.data(),ids.size()*4);
    }

    VkPipeline makePipeline(VkRenderPass pass) {
        const char* vertex=scene.animated?"buddy_skinned":"buddy_mesh";
        auto vs=shader(vertex), fs=shader("buddy_surface");
        VkPipelineShaderStageCreateInfo stages[]={
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_VERTEX_BIT,vs,vertex},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_FRAGMENT_BIT,fs,"buddy_surface"}};
        VkVertexInputBindingDescription bindings[]={{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX},
                                                   {1,sizeof(Bone),VK_VERTEX_INPUT_RATE_INSTANCE},
                                                   {2,32,VK_VERTEX_INPUT_RATE_VERTEX}};
        VkVertexInputAttributeDescription attr[11]{};
        for (u32 i=0;i<3;++i) attr[i]={i,0,VK_FORMAT_R32G32B32A32_SFLOAT,i*16};
        for (u32 i=3;i<7;++i) attr[i]={i,0,VK_FORMAT_R32_UINT,48+(i-3)*4};
        for (u32 i=7;i<10;++i) attr[i]={i,1,VK_FORMAT_R32G32B32A32_SFLOAT,(i-7)*16};
        if (scene.animated) {
            attr[0].binding=2;
            attr[10]={10,2,VK_FORMAT_R32G32B32A32_SFLOAT,16};
        }
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        input.vertexBindingDescriptionCount=scene.animated?3:2; input.pVertexBindingDescriptions=bindings;
        input.vertexAttributeDescriptionCount=scene.animated?11:10; input.pVertexAttributeDescriptions=attr;
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        view.viewportCount=view.scissorCount=1;
        VkDynamicState dynamic[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount=2; dyn.pDynamicStates=dynamic;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.lineWidth=1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable=depth.depthWriteEnable=VK_TRUE; depth.depthCompareOp=VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState color{};
        color.colorWriteMask=15;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount=1; blend.pAttachments=&color;
        VkGraphicsPipelineCreateInfo p{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        p.layout=drawLayout; p.renderPass=pass;
        p.stageCount=2; p.pStages=stages; p.pVertexInputState=&input; p.pInputAssemblyState=&assembly;
        p.pViewportState=&view; p.pDynamicState=&dyn; p.pRasterizationState=&raster;
        p.pMultisampleState=&ms; p.pDepthStencilState=&depth; p.pColorBlendState=&blend;
        VkPipeline out;
        VK(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&p,nullptr,&out));
        vkDestroyShaderModule(device,vs,nullptr);
        vkDestroyShaderModule(device,fs,nullptr);
        return out;
    }

    void draw(VkRenderPass pass,VkPipeline pipeline,VkFramebuffer fb,VkExtent2D extent) {
        VkClearValue clears[2]{};
        clears[1].depthStencil.depth=1;
        VkRenderPassBeginInfo start{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        start.renderPass=pass; start.framebuffer=fb; start.renderArea.extent=extent;
        start.clearValueCount=2; start.pClearValues=clears;
        vkCmdBeginRenderPass(cmd,&start,VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0,0,float(extent.width),float(extent.height),0,1};
        vkCmdSetViewport(cmd,0,1,&vp);
        vkCmdSetScissor(cmd,0,1,&start.renderArea);
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
        VkBuffer buffers[]={vertices.handle,camera.handle,skinOutput.handle};
        VkDeviceSize offsets[]={0,0,0};
        vkCmdBindVertexBuffers(cmd,0,scene.animated?3:2,buffers,offsets);
        vkCmdBindIndexBuffer(cmd,indices.handle,0,VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,drawLayout,1,1,&state,0,nullptr);
        for (auto& m:materials) {
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,drawLayout,0,1,&m.set,0,nullptr);
            vkCmdDrawIndexed(cmd,m.count,1,m.first,0,0);
        }
        vkCmdEndRenderPass(cmd);
    }

    void closeRenderer() {
        if (scene.animated) closeAnimation();
        for (auto& stage:solver) {
            vkDestroyPipeline(device,stage.pipeline,nullptr);
            vkDestroyPipelineLayout(device,stage.layout,nullptr);
            vkDestroyDescriptorSetLayout(device,stage.schema,nullptr);
        }
        for (auto& m:materials) release(m.image);
        release(simulation); release(vertices); release(indices); release(camera);
        vkDestroyPipelineLayout(device,drawLayout,nullptr);
        vkDestroyDescriptorSetLayout(device,stateSchema,nullptr);
        vkDestroyDescriptorSetLayout(device,materialSchema,nullptr);
        closeDevice();
    }
};
