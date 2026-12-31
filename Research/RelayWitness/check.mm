#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "oracle.hpp"
#include <cstdio>
#include <cstring>

using namespace witness;
constexpr size_t pad=256;

static int run(const char *path,bool barrier) {
    static_assert(std::endian::native==std::endian::little);
    Oracle ref;
    if (barrier && (putchar('R')==EOF || fflush(stdout) || getchar()!='G')) return 2;
    auto dev=MTLCreateSystemDefaultDevice();
    if (!dev || ![dev.name isEqualToString:@"Apple M5 Pro"]) return 3;
    NSString *name=[NSString stringWithUTF8String:path];
    if (!name.length) return 4;
    NSError *err=nil;
    auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:name] error:&err];
    auto queue=[dev newCommandQueue];
    if (!lib || err || !queue) return 5;
    U shape[]={M,N,K,1};
    struct View {const void *data; size_t bytes;};
    auto view=[](const auto& v){return View{v.data(),v.size()*sizeof(v[0])};};
    View expected[]={view(ref.x),view(ref.codes),view(ref.scales),view(ref.biases),
        view(ref.y),view(ref.finalWords),{shape,sizeof(shape)},view(ref.coeff),view(ref.prefixes)};
    id<MTLBuffer> buf[9]={};
    for (int i=0;i<9;++i) {
        size_t size=expected[i].bytes+2*pad;
        buf[i]=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!buf[i] || !buf[i].contents || buf[i].length!=size) return 6;
    }
    for (int pass=0;pass<3;++pass) {
        shape[3]=pass!=2;
        int count=pass==0?9:7;
        NSString *entry=pass==0?@"relay_tap":@"relay_panel";
        auto fn=[lib newFunctionWithName:entry];
        if (!fn) return 7;
        auto pipe=[dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe || err || pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<128)
            return 8;
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return 9;
        [enc setComputePipelineState:pipe];
        for (int i=0;i<count;++i) {
            memset(buf[i].contents,255,buf[i].length);
            if (i<4 || i==6)
                memcpy(static_cast<uint8_t*>(buf[i].contents)+pad,expected[i].data,expected[i].bytes);
            [enc setBuffer:buf[i] offset:pad atIndex:i];
        }
        [enc dispatchThreadgroups:MTLSizeMake(N/32,(M+63)/64,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted || cmd.error) return 10;
        for (int i: {0,1,2,3,6,7,8,5,4}) {
            if (i>=count) continue;
            auto bytes=static_cast<const uint8_t*>(buf[i].contents);
            for (size_t j=0;j<pad;++j)
                if (bytes[j]!=255 || bytes[pad+expected[i].bytes+j]!=255) return 11;
            for (size_t j=0;j<expected[i].bytes;++j) {
                int want=i==5 && pass==2 ? 255 : static_cast<const uint8_t*>(expected[i].data)[j];
                if (bytes[pad+j]!=want) {
                    fprintf(stderr,"pass=%d buffer=%d byte=%zu expected=%02x actual=%02x\n",
                            pass,i,j,want,bytes[pad+j]);
                    return 12;
                }
            }
        }
    }
    if (printf("{\"ok\":true,\"passes\":3,\"coefficients\":%u,\"prefixes\":%u,"
               "\"final_fp32\":%u,\"final_bf16\":%u}\n",N*K,K/16*M*N,2*M*N,3*M*N)<0 ||
        fflush(stdout) || (barrier && getchar()!='E')) return 13;
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        if (argc!=2 && !(argc==3 && !strcmp(argv[2],"--barrier"))) return 1;
        return run(argv[1],argc==3);
    }
}
