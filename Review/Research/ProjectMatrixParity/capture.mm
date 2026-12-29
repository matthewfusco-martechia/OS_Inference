// A bounded model-free, one-process observation. No timing or dispatch authority.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int capture(const char *arg) {
    static_assert(std::endian::native==std::endian::little);
    uint32_t count=0;
    const char *end=arg+strlen(arg);
    auto parsed=std::from_chars(arg,end,count);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end || !count || count>1088 || arg[0]=='0') return 2;
    std::vector<uint16_t> input(count*768);
    size_t len=input.size()*sizeof(uint16_t);
    if (fread(input.data(),1,len,stdin)!=len || fgetc(stdin)!=EOF || ferror(stdin)) return 3;
    for (uint16_t v:input) if ((v&0x7f80u)==0x7f80u) return 4;
    auto device=MTLCreateSystemDefaultDevice();
    if (!device || ![device.name isEqualToString:@"Apple M5 Pro"] ||
          NSProcessInfo.processInfo.physicalMemory!=(48ull<<30)) return 5;
    NSError *err=nil;
    auto opts=[MTLCompileOptions new];
    opts.languageVersion=MTLLanguageVersion4_0;
    auto code=[NSString stringWithContentsOfFile:@"registered.metal" encoding:NSUTF8StringEncoding error:&err];
    if (!code || err) return 6;
    auto lib=[device newLibraryWithSource:code options:opts error:&err];
    if (!lib) return 7;
    auto kernel=[lib newFunctionWithName:@"capture_prefixes"];
    if (!kernel) return 8;
    auto pipeline=[device newComputePipelineStateWithFunction:kernel error:&err];
    if (!pipeline || pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<32) return 9;
    auto src=[device newBufferWithBytes:input.data() length:len options:MTLResourceStorageModeShared];
    constexpr size_t guard=256;
    const size_t bytes=count*2048;
    auto dst=[device newBufferWithLength:bytes+2*guard options:MTLResourceStorageModeShared];
    if (!src || !dst || src.length!=len || dst.length!=bytes+2*guard) return 10;
    memset(dst.contents,0xff,dst.length);
    auto queue=[device newCommandQueue];
    auto command=[queue commandBuffer];
    auto enc=[command computeCommandEncoder];
    if (!enc) return 11;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:guard atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status!=MTLCommandBufferStatusCompleted || command.error) return 12;
    if (memcmp(input.data(),src.contents,len)) return 13;
    auto p=static_cast<const uint8_t*>(dst.contents);
    for (size_t k=0; k<guard; ++k) if (p[k]!=255 || p[k+guard+bytes]!=255) return 14;
    for (size_t k=0; k<bytes; k+=4) {
        uint32_t v;
        memcpy(&v,p+guard+k,4);
        if ((v&0x7f800000u)==0x7f800000u) return 15;
    }
    if (fwrite(p+guard,1,bytes,stdout)!=bytes || fflush(stdout)!=0) return 16;
    return 0;
}

int main(int argc,char **argv) {
    @autoreleasepool { return argc==2 ? capture(argv[1]) : 1; }
}
