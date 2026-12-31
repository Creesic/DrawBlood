#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using u32 = uint32_t;
using Bytes = std::vector<uint8_t>;

inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

template<class T> std::vector<T> readFile(const fs::path& path, size_t count = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto size = in.tellg();
    require(size > 0 && size <= 128*1024*1024 && size_t(size) % sizeof(T) == 0 &&
            (!count || size_t(size) == count*sizeof(T)), "Invalid file: " + path.filename().string());
    std::vector<T> out(size_t(size) / sizeof(T));
    in.seekg(0);
    require(bool(in.read(reinterpret_cast<char*>(out.data()), size)), "Short file");
    return out;
}

struct V {
    float x, y, z;
    V operator+(V b) const { return {x+b.x, y+b.y, z+b.z}; }
    V operator-(V b) const { return {x-b.x, y-b.y, z-b.z}; }
    V operator*(float k) const { return {x*k,y*k,z*k}; }
    float dot(V b) const { return x*b.x+y*b.y+z*b.z; }
    V unit() const { return *this * (1.f/std::sqrt(std::max(1e-10f, dot(*this)))); }
};
struct Row { V xyz; float w; };
struct Bone {
    Row row[3];
    V apply(V p, float w) const {
        auto f = [&](Row r) { return r.xyz.dot(p)+w*r.w; };
        return {f(row[0]), f(row[1]), f(row[2])};
    }
};
struct Pose { Bone bones[192]; Row joints[22]; };
struct Skin {
    Row bind, normal, unused;
    u32 bones[4];
    float skin[4];
    u32 nodes[4];
    float weights[4];
    Row morph;
};
struct Vertex {
    Row position;
    float u,v,light,rim;
    float weight[4];
    u32 index[4];
};
struct UV { float u,v; };
struct Face { u32 ids[3], material; };
struct Size { u32 w,h; };
static_assert(sizeof(Pose)==9568 && sizeof(Skin)==128 && sizeof(Vertex)==64 && sizeof(Bone)==48);

struct Scene {
    static constexpr u32 N=24951, materials=13, extra=12;
    std::vector<Skin> mesh;
    std::vector<Pose> poses;
    struct Bounds { V lo,hi; };
    std::vector<Bounds> bounds;
    u32 frames{};
    bool animated;
    std::vector<UV> uv;
    std::array<std::vector<u32>, materials> batches;
    std::vector<Size> sizes;
    Bytes initial, drives;
    std::array<size_t,7> offsets{};
    std::array<std::vector<int>,4> slots;
    float yaw=.10f, pitch=.11f, zoom=1, height=2;
    V center{};

    explicit Scene(const fs::path& folder, bool gpuAnimation):animated(gpuAnimation) {
        mesh=readFile<Skin>(folder/"vertices.bin", N);
        uv=readFile<UV>(folder/"uv.bin", N);
        if (animated) {
            bounds=readFile<Bounds>("bounds.bin");
            frames=u32(bounds.size());
        } else {
            poses=readFile<Pose>(folder/"sit_and_stand.pose");
            frames=u32(poses.size()-1);
        }
        require(frames>=1 && frames<=600, "Invalid animation");
        for (const auto& v:mesh) for (int i=0;i<4;++i)
            require(v.bones[i]<192 && v.nodes[i]<3000, "Invalid deformation index");
        for (auto face:readFile<Face>(folder/"triangles.bin",36470)) {
            require(face.material<materials, "Invalid material");
            for (auto i:face.ids) {
                require(i<N, "Invalid mesh index");
                batches[face.material].push_back(i);
            }
        }
        sizes=readFile<Size>(folder/"textures.bin",materials);
        for (auto [w,h]:sizes) require(w && h && w<=4096 && h<=4096,"Invalid texture dimensions");
        initial=readFile<uint8_t>("initial.bin");
        drives=readFile<uint8_t>("drives.bin",600*48000);
        std::ifstream layout("layout.txt");
        const size_t bytes[]={96000,48000,168000,96000,96000,96000,16};
        size_t end=0;
        for (int i=0;i<7;++i) {
            size_t& off=offsets[i];
            require(bool(layout>>off) && off>=end && off%256==0 && off<initial.size() &&
                    off+bytes[i]<=initial.size(), "Bad simulation range");
            end=off+bytes[i];
        }
        const std::array<std::vector<int>,4> expected={{{0,1,3,6},{3,2,4,6},{4,1,5,6},{5,0,6}}};
        for (int i=0;i<4;++i) for (int want:expected[i]) {
            int slot;
            require(bool(layout>>slot) && slot==want,"Bad solver binding");
            slots[i].push_back(slot);
        }
        u32 n;
        memcpy(&n,initial.data()+offsets[6],4);
        require(n==3000, "Bad simulation capacity");
    }

    void attributes(Vertex* out) const {
        for (u32 i=0;i<N;++i) {
            auto& a=out[i];
            auto& v=mesh[i];
            a={};
            a.u=uv[i].u; a.v=uv[i].v;
            for (int j=0;j<4;++j) {
                a.index[j]=v.nodes[j]*2;
                a.weight[j]=v.weights[j]*v.bind.w;
            }
        }
    }

    Bounds cpuSkin(u32 frame, Vertex* out, V front) const {
        const Pose& pose=poses[frame+1];
        V lo{1e6f,1e6f,1e6f}, hi=lo*-1;
        for (size_t i=0;i<N;++i) {
            const Skin& v=mesh[i];
            V bind=v.bind.xyz+v.morph.xyz*pose.joints[0].w, p{}, normal{};
            auto& a=out[i];
            for (int j=0;j<4;++j) {
                auto& bone=pose.bones[v.bones[j]];
                p=p+bone.apply(bind,1)*v.skin[j];
                normal=normal+bone.apply(v.normal.xyz,0)*v.skin[j];
            }
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
            a.position={p,1};
            V n=normal.unit();
            float key=std::clamp(n.dot({.30f,.58f,.74f}),-1.f,1.f);
            a.light=.69f+.16f*std::clamp(3*key+.5f,0.f,1.f)+.13f*key;
            float rim=1-std::abs(n.dot(front));
            a.rim=.09f*rim*rim*rim;
        }
        return {lo,hi};
    }

    void update(u32 frame, Vertex* out, Bone& camera, float aspect, bool advance) {
        float c=std::cos(yaw),s=std::sin(yaw),t=std::cos(pitch),u=std::sin(pitch);
        V right{c,0,-s}, up{-u*s,t,-u*c}, front{t*s,u,t*c};
        const auto [lo,hi]=animated?bounds[frame]:cpuSkin(frame,out,front);
        V aim=(lo+hi)*.5f;
        float fit=std::max({1.68f, (hi.y-lo.y)*1.22f, (hi.x-lo.x)*1.28f/aspect});
        if (frame==0) { center=aim; height=fit; }
        else if (advance) { center=center*.87f+aim*.13f; height=std::max(fit,height*.94f+fit*.06f); }
        float scale=zoom*2/height;
        auto row=[&](V axis,float k,float bias) { return Row{axis*k,bias-axis.dot(center)*k}; };
        camera={row(right,scale/aspect,0),row(up,-scale,0),row(front,-.14f,.5f)};
    }

    void stage(Vertex* out) const {
        // Screen background, ledge top and front. Zero weights leave the stage rigid.
        auto quad=[&](int start,V a,V b,V d,float w,float light) {
            for (int j=0;j<4;++j) {
                auto& q=out[N+start+j];
                q={};
                float u=float(j==1||j==2), v=float(j>=2);
                q.position={a+(b-a)*u+(d-a)*v,w};
                q.u=(.5f+u*1023)/1024;
                q.v=start==8 ? .65f-.60f*v : (.5f+v*1023)/1024;
                q.light=light;
            }
        };
        quad(0,{-1,-1,.999f},{1,-1,.999f},{-1,1,.999f},0,1);
        quad(4,{-3.25f,0,-1.1f},{-.55f,0,-1.1f},{-3.25f,0,0},1,1);
        quad(8,{-3.25f,0,0},{-.55f,0,0},{-3.25f,-.095f,0},1,.62f);
    }
};
