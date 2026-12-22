// Apple JSON adapter. Tensor payloads are shared by MLX and the graphics backend.
#import <Foundation/Foundation.h>
#include "Backend.hpp"
#include <cmath>
#include <set>
#include <unordered_set>

namespace oscilla {
namespace {
NSDictionary *object(id value) {
    require([value isKindOfClass:[NSDictionary class]], "Expected JSON object");
    return value;
}
NSDictionary *parse(NSData *data) {
    require(data && data.length <= 100000000, "Missing or oversized model metadata");
    return object([NSJSONSerialization JSONObjectWithData:data options:0 error:nil]);
}
uint64_t integer(id v, uint64_t maximum = UINT32_MAX) {
    require([v isKindOfClass:[NSNumber class]] && [v doubleValue] >= 0 &&
            [v doubleValue] <= maximum && [v doubleValue] == [v unsignedLongLongValue],
            "Invalid metadata integer");
    return [v unsignedLongLongValue];
}
float positive(id v) {
    require([v isKindOfClass:[NSNumber class]] && std::isfinite([v floatValue]) && [v floatValue] > 0,
            "Expected positive model parameter");
    return [v floatValue];
}
OscConfig config(NSDictionary *d) {
    NSDictionary *q = object(d[@"quantization"]);
    require([d[@"model_type"] isEqual:@"qwen3"] && integer(q[@"bits"]) == 4 &&
            integer(q[@"group_size"]) == 64 && integer(d[@"head_dim"]) == 128 &&
            (!q[@"mode"] || [q[@"mode"] isEqual:@"affine"]) &&
            ![d[@"use_sliding_window"] boolValue] && ![d[@"attention_bias"] boolValue] &&
            [d[@"hidden_act"] isEqual:@"silu"], "Requires dense Qwen3 BF16 with affine 4-bit group-64 weights");
    auto field = [&](NSString *key) { return uint32_t(integer(d[key])); };
    OscConfig c{field(@"hidden_size"), field(@"intermediate_size"), field(@"num_hidden_layers"),
        field(@"num_attention_heads"), field(@"num_key_value_heads"), field(@"vocab_size"),
        field(@"max_position_embeddings"), positive(d[@"rms_norm_eps"]), positive(d[@"rope_theta"]),
        bool(integer(d[@"tie_word_embeddings"], 1)), 1.0f};
    if (d[@"rope_scaling"] && d[@"rope_scaling"] != [NSNull null]) {
        NSDictionary *rope = object(d[@"rope_scaling"]);
        require(rope.count == 3 && [rope[@"rope_type"] isEqual:@"yarn"] &&
                integer(rope[@"original_max_position_embeddings"]) == 32768 &&
                integer(rope[@"factor"]) == 4 && c.context == 131072 &&
                c.hidden == 5120 && c.layers == 40 && c.kv_heads == 8,
                "Expected the Qwen3-14B 128K YaRN profile from scripts/long_context.py");
        c.yarn_factor = 4.0f;
    }
    require(c.hidden && c.hidden <= 8192 && c.hidden % 512 == 0 && c.intermediate &&
            c.intermediate <= 65536 && c.intermediate % 512 == 0 && c.layers && c.layers <= 128 &&
            c.kv_heads && c.heads && c.heads <= 128 && c.heads % c.kv_heads == 0 &&
            c.heads / c.kv_heads <= 32 && c.heads % 4 == 0 && c.vocab && c.vocab % 8 == 0 &&
            c.vocab <= 262144 && c.context && c.context <= 262144, "Unsupported Qwen3 dimensions");
    return c;
}
} // namespace

Checkpoint readCheckpoint(const char *path) {
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:path];
        auto read = [&](NSString *file) {
            return parse([NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:file]]);
        };
        Checkpoint result;
        result.config = config(read(@"config.json"));
        NSString *index = @"model.safetensors.index.json";
        std::set<std::string> names;
        NSDictionary *map = nil;
        if ([[NSFileManager defaultManager] fileExistsAtPath:[dir stringByAppendingPathComponent:index]]) {
            map = object(read(index)[@"weight_map"]);
            for (NSString *name in map.allValues) {
                require([name isKindOfClass:[NSString class]] && [name hasSuffix:@".safetensors"] &&
                        [name isEqual:name.lastPathComponent] && strlen(name.UTF8String) ==
                        [name lengthOfBytesUsingEncoding:NSUTF8StringEncoding], "Invalid weight filename");
                names.insert(name.UTF8String);
            }
        } else names.insert("model.safetensors");
        require(!names.empty() && names.size() <= 128, "Invalid number of shards");
        std::unordered_set<std::string> seen;
        for (const auto& file : names) {
            NSString *name = [NSString stringWithUTF8String:file.c_str()];
            auto shard = std::make_unique<Mapping>([dir stringByAppendingPathComponent:name].fileSystemRepresentation);
            uint64_t size;
            memcpy(&size, shard->address, 8);
            require(size <= shard->size - 8 && size <= 100000000, "Invalid safetensors header length");
            size_t data = size + 8;
            NSDictionary *header = parse([NSData dataWithBytes:static_cast<char *>(shard->address) + 8 length:size]);
            for (NSString *key in header) {
                if ([key isEqual:@"__metadata__"]) continue;
                require(!map || [map[key] isEqual:name], "Tensor does not match index");
                require(seen.insert(key.UTF8String).second, "Duplicate tensor");
                NSDictionary *entry = object(header[key]);
                NSArray *shape = entry[@"shape"], *range = entry[@"data_offsets"];
                require([shape isKindOfClass:[NSArray class]] && (shape.count == 1 || shape.count == 2) &&
                        [range isKindOfClass:[NSArray class]] && range.count == 2, "Invalid tensor descriptor");
                bool packed = [entry[@"dtype"] isEqual:@"U32"];
                require(packed || [entry[@"dtype"] isEqual:@"BF16"], "Expected U32 or BF16");
                auto rows = uint32_t(integer(shape[0], 262144));
                auto cols = shape.count == 1 ? 0u : uint32_t(integer(shape[1], 262144));
                size_t start = integer(range[0], shard->size - data), end = integer(range[1], shard->size - data);
                require(rows && (shape.count == 1 || cols) && end > start &&
                        end - start == size_t(rows) * (cols ? cols : 1) * (packed ? 4 : 2),
                        "Tensor shape does not match its byte range");
                require((data + start) % 4 == 0 && (end - start) % 4 == 0,
                        "Weights need word alignment. Run scripts/prepare-model.py on the original folder");
                result.tensors.push_back({key.UTF8String, result.files.size(), data + start, rows, cols, packed});
            }
            result.files.push_back(std::move(shard));
        }
        require(!map || map.count == seen.size(), "Index references missing weights");
        return result;
    }
}
} // namespace oscilla
