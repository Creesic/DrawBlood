#pragma once
#include "vulkan.hpp"

struct Stage {
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    VkDescriptorSetLayout schema{};
    VkDescriptorSet set{};
};

// Three compiled kernels. Each ancestor pass reads the preceding palette
// and writes a disjoint buffer. All descriptors persist across frames.
struct Animation: Vulkan {
    static constexpr u32 rows=582, keyStride=592*16, lanes=Scene::N*2;
    Stage blend, compose, skin;
    VkDescriptorSet levels[4]{};
    Buffer keys, parents[4], palette[2], bindData, boneIds, skinOutput, params;
    VkQueryPool times{};
    float period{};
    std::ofstream observations, timings;

    // Copy once during initialization, keeping repeated mesh and pose reads
    // in device-local memory even when the host-visible heap is system RAM.
    Buffer resident(const void* data,size_t bytes) {
        auto staging=buffer(bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        memcpy(staging.data,data,bytes);
        auto b=buffer(bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,true);
        begin();
        VkBufferCopy range{0,0,bytes};
        vkCmdCopyBuffer(cmd,staging.handle,b.handle,1,&range);
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&ready,0,nullptr,0,nullptr);
        submit();
        release(staging);
        return b;
    }

    Buffer immutable(const char* path, size_t bytes) {
        auto data=readFile<uint8_t>(path,bytes);
        return resident(data.data(),bytes);
    }

    void makeStage(Stage& s, const char* name, std::vector<VkDescriptorType> types) {
        types.push_back(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        s.schema=schema(types,VK_SHADER_STAGE_COMPUTE_BIT);
        s.layout=layout({s.schema});
        s.set=bindSet(s.schema);
        auto mod=shader(name);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout=s.layout;
        ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,mod,name};
        VK(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&s.pipeline));
        vkDestroyShaderModule(device,mod,nullptr);
    }

    void descriptor(VkDescriptorSet set,u32 slot,Buffer b,size_t size,
                    VkDescriptorType type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,size_t offset=0) {
        VkDescriptorBufferInfo range{b.handle,offset,size};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet=set; w.dstBinding=slot; w.descriptorCount=1; w.pBufferInfo=&range; w.descriptorType=type;
        vkUpdateDescriptorSets(device,1,&w,0,nullptr);
    }

    void setupAnimation(const Scene& scene,const Vertex* vertices,bool verify) {
        constexpr auto ssbo=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        constexpr auto dynamic=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        constexpr auto uniform=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(gpu,&props);
        require(keyStride%props.limits.minStorageBufferOffsetAlignment==0 &&
            256%props.limits.minUniformBufferOffsetAlignment==0,"Incompatible animation alignment");
        keys=immutable("keys.bin",keyStride*scene.frames);
        bindData=immutable("bind.bin",lanes*48);
        boneIds=immutable("bones.bin",lanes*48);
        for (auto& b:palette) b=buffer(rows*16,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        skinOutput=buffer((Scene::N+Scene::extra)*32,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        auto* tail=reinterpret_cast<Row*>(skinOutput.data)+lanes;
        for (u32 i=0;i<Scene::extra;++i) {
            tail[2*i]=vertices[Scene::N+i].position;
            tail[2*i+1]={{0,0,0},1};
        }
        params=buffer(512,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        struct Params { u32 count; float weight; u32 pad[2]; };
        Params pose{rows,0,{}}, model{lanes,1,{}};
        memcpy(params.data,&pose,sizeof pose);
        memcpy(params.data+256,&model,sizeof model);

        makeStage(blend,"buddy_keyframe",{dynamic,dynamic,ssbo});
        descriptor(blend.set,0,keys,rows*16,dynamic);
        descriptor(blend.set,1,keys,rows*16,dynamic);
        descriptor(blend.set,2,palette[0],rows*16);
        descriptor(blend.set,3,params,16,uniform);
        makeStage(compose,"buddy_hierarchy",{ssbo,ssbo,ssbo});
        auto ids=readFile<u32>("parents.bin",4*rows*4);
        for (u32 i=0;i<4;++i) {
            parents[i]=resident(ids.data()+i*rows*4,rows*16);
            auto set=levels[i]=i?bindSet(compose.schema):compose.set;
            descriptor(set,0,palette[i%2],rows*16);
            descriptor(set,1,parents[i],rows*16);
            descriptor(set,2,palette[1-i%2],rows*16);
            descriptor(set,3,params,16,uniform);
        }
        makeStage(skin,"buddy_skin",{ssbo,ssbo,ssbo,ssbo});
        descriptor(skin.set,0,bindData,lanes*48);
        descriptor(skin.set,1,boneIds,lanes*48);
        descriptor(skin.set,2,palette[0],rows*16);
        descriptor(skin.set,3,skinOutput,lanes*16);
        descriptor(skin.set,4,params,16,uniform,256);
        if (verify) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType=VK_QUERY_TYPE_TIMESTAMP; qi.queryCount=3;
            VK(vkCreateQueryPool(device,&qi,nullptr,&times));
            period=props.limits.timestampPeriod;
            observations.open("palettes.bin",std::ios::binary);
            timings.open("animation-us.csv");
        }
        trace<<"ANIMATION|"<<scene.frames<<"|"<<Scene::N<<"|4 hierarchy passes"<<std::endl;
    }

    void animate(u32 frame,u32 frames,bool half) {
        float alpha=half?.5f:0.f;
        memcpy(params.data+4,&alpha,4);
        u32 offsets[]={frame*keyStride,std::min(frame+1,frames-1)*keyStride};
        auto run=[&](Stage& s,VkDescriptorSet set,u32 count,bool sample) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.pipeline);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.layout,0,1,&set,
                                    sample?2:0,sample?offsets:nullptr);
            vkCmdDispatch(cmd,(count+63)/64,1,1);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        };
        if (times) {
            vkCmdResetQueryPool(cmd,times,0,3);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,times,0);
        }
        run(blend,blend.set,rows,true);
        for (auto set:levels) run(compose,set,rows,false);
        if (times) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,times,1);
        run(skin,skin.set,lanes,false);
        if (times) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,times,2);
    }

    void auditAnimation(u32 shown) {
        uint64_t ticks[3];
        VK(vkGetQueryPoolResults(device,times,0,3,sizeof ticks,ticks,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        timings<<(ticks[1]-ticks[0])*period/1000.0<<","<<(ticks[2]-ticks[1])*period/1000.0<<"\n";
        observations.write(reinterpret_cast<char*>(palette[0].data),rows*16);
        if (shown%60<2) {
            std::ofstream sample("skinOutput-"+std::to_string(shown)+".bin",std::ios::binary);
            sample.write(reinterpret_cast<char*>(skinOutput.data),lanes*16);
        }
    }

    void closeAnimation() {
        for (auto s:{blend,compose,skin}) {
            vkDestroyPipeline(device,s.pipeline,nullptr);
            vkDestroyPipelineLayout(device,s.layout,nullptr);
            vkDestroyDescriptorSetLayout(device,s.schema,nullptr);
        }
        for (auto& b:parents) release(b);
        for (auto& b:palette) release(b);
        release(keys); release(bindData); release(boneIds); release(skinOutput); release(params);
        vkDestroyQueryPool(device,times,nullptr);
    }
};
