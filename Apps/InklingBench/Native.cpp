// Metal execution on the same command stream as the MLX attention graph.
// Adapter follows the vMLX InklingVerifyAttention primitive lifetime convention.
#include "include/OscInkling.h"
#include "OscDispatch.hpp"
#include "mlx/backend/metal/utils.h"
#include "mlx/c/private/array.h"
#include "mlx/c/private/stream.h"
#include "mlx/primitives.h"
#include <atomic>
#include <cstdlib>

namespace {
using namespace mlx::core;
std::atomic<uint64_t> calls{0};
const char* source =
#include "OscExpert.h"
;
using oscilla::inkling::Fusion;
Fusion mode() {
    const char *option=std::getenv("OSC_FUSE");
    if (!option) return Fusion::off;
    if (std::string(option)=="paired") return Fusion::paired;
    if (std::string(option)=="wide") return Fusion::wide;
    if (std::string(option)=="small") return Fusion::small;
    return Fusion::off;
}
struct Encoder {
    metal::CommandEncoder& enc;
    metal::Device& device;
    MTL::Library* lib;
    const std::vector<array>& in;
    array &gu, &act, &out;
    void project(oscilla::inkling::Projection p, bool down) {
        int i=down ? 6 : 3;
        enc.set_compute_pipeline_state(device.get_kernel(p.name,lib));
        enc.set_input_array(down ? act : in[0],0);
        for(int j=0;j<3;++j) enc.set_input_array(in[i+j],1+j);
        enc.set_input_array(in[1],4);
        enc.set_output_array(down ? out : gu,5);
        enc.set_input_array(in[2],6);
        enc.dispatch_threads(MTL::Size(p.threads(),8,1), MTL::Size(p.block(),1,1));
    }
    void activate() {
        enc.set_compute_pipeline_state(device.get_kernel("osc_act",lib));
        enc.set_input_array(gu,0);
        enc.set_input_array(in[2],1);
        enc.set_output_array(act,2);
        enc.dispatch_threads(MTL::Size(8*1152,1,1), MTL::Size(256,1,1));
    }
};

class Experts final : public UnaryPrimitive {
    int g,d;
public:
    Experts(Stream s,int gb,int db): UnaryPrimitive(s),g(gb),d(db) {}
    const char* name() const override {return "OscillaInklingExperts";}
    void eval_cpu(const std::vector<array>&,array&) override {
        throw std::runtime_error("Inkling native experts require Metal");
    }
    void eval_gpu(const std::vector<array>& in,array& out) override {
        auto& dev=metal::device(stream().device);
        auto* lib=dev.get_library("osc_inkling_128",[]{return std::string(source);});
        auto& enc=metal::get_command_encoder(stream());
        static const Fusion fusion=mode();
        array act({8,1152},float32,nullptr,{});
        array gu=fusion==Fusion::off ? array({8,2304},float32,nullptr,{}) : act;
        for(auto* a:{&act,&out}) a->set_data(allocator::malloc(a->nbytes()));
        if(fusion==Fusion::off) {
            gu.set_data(allocator::malloc(gu.nbytes()));
            enc.add_temporary(gu);
        }
        enc.add_temporary(act);
        Encoder adapter{enc,dev,lib,in,fusion==Fusion::off ? gu : act,act,out};
        oscilla::inkling::encode(adapter,g,d,fusion);
        calls.fetch_add(1,std::memory_order_relaxed);
    }
};
}
extern "C" uint64_t osc_inkling_calls() {return calls.load();}
extern "C" bool osc_inkling_experts(mlx_array* result,mlx_array x,mlx_array ids,mlx_array caps,
    mlx_array gate,mlx_array gs,mlx_array gb,mlx_array down,mlx_array ds,mlx_array db,mlx_stream requested) {
    try {
        using namespace mlx::core;
        auto s=mlx_stream_get_(requested);
        if(!result || s.device.type!=Device::gpu) return false;
        std::vector<array> a;
        for(auto h:{x,ids,caps,gate,gs,gb,down,ds,db}) {
            auto v=mlx_array_get_(h);
            if(!v.flags().row_contiguous) return false;
            a.push_back(v);
        }
        if(a[0].size()!=2304 || a[0].dtype()!=float32 || a[1].size()!=8 ||
           a[1].dtype()!=uint32 || a[2].size()!=2 || a[2].dtype()!=float32) return false;
        auto bits=[&](int i,int k){
            if(a[i].ndim()!=3 || a[i].dtype()!=uint32) return 0;
            int b=a[i].shape(2)*32/k;
            if((b!=2 && b!=3) || a[i].shape()!=Shape{128,2304,k*b/32}) return 0;
            for(int j:{i+1,i+2})
                if(a[j].dtype()!=bfloat16 || a[j].shape()!=Shape{128,2304,k/128}) return 0;
            return b;
        };
        int g=bits(3,2304),d=bits(6,1152);
        if(!g || !d) return false;
        mlx_array_set_(*result,array({1,8,1,2304},float32,std::make_shared<Experts>(s,g,d),std::move(a)));
        return true;
    } catch(const std::exception&) { return false; }
}

#include "mlx/transforms.h"
#include "mlx/ops.h"
#include <deque>
namespace {
struct Graph {
    mlx::core::array logits;
    OscForward forward;
    void* owner;
    mlx::core::Stream s;
    std::deque<mlx::core::array> queue;
    static bool submit(void* context,uint32_t step) {
        auto& g=*static_cast<Graph*>(context);
        try {
            using namespace mlx::core;
            if(step) {
                // Retain the feedback token on the execution stream. The Swift
                // adapter copies the borrowed input handle before making a graph.
                mlx_array input{&g.queue.back()};
                mlx_array output{&g.logits};
                if(!g.forward(g.owner,input,&output)) return false;
            }
            if(g.logits.size()!=200058 && g.logits.size()!=201024) return false;
            auto next=reshape(argmax(g.logits,g.s),{1,1},g.s);
            async_eval(next);
            g.queue.push_back(std::move(next));
            return true;
        } catch(...) {return false;}
    }
    static bool read(void* context,uint32_t* token) {
        auto& g=*static_cast<Graph*>(context);
        try {
            *token=g.queue.front().item<uint32_t>();
            g.queue.pop_front();
            return true;
        } catch(...) {return false;}
    }
    static bool finish(void* context) {
        auto& g=*static_cast<Graph*>(context);
        try {while(!g.queue.empty()) {uint32_t n; if(!read(context,&n)) return false;} return true;}
        catch(...) {return false;}
    }
};
}
extern "C" bool osc_inkling_run(mlx_array logits,uint32_t limit,OscForward next,
                                 OscInklingEmit emit,void* user,mlx_stream stream) {
    if(!next || !user) return false;
    try {
        Graph graph{mlx_array_get_(logits),next,user,mlx_stream_get_(stream),{}};
        return osc_inkling_generate({&graph,Graph::submit,Graph::read,Graph::finish},limit,emit,user);
    } catch(...) {return false;}
}
