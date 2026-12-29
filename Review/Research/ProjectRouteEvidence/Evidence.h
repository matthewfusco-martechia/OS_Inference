// Generated from AC-02 for research only. Host identity is declared.
#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace osc::evidence {
struct Route {
    std::string_view build, binary, config;
};
struct Workload {
    std::string_view prompt, predictions;
};
struct Profile {
    std::string_view host, power;
    std::uint64_t ramBytes;
    std::uint32_t n, width, outputLimit;
    std::string_view checkpoint, tokenizer, execution, plan;
    Route original, current;
    std::string_view marker;
    Workload dictionary, logbook;
    std::uint64_t originalNs, currentNs, peakBytes, originalPeakBytes, allocatedKV;
    std::uint32_t points, pairs, wins, originalSamples, currentSamples,
                  correctFields, totalFields, correctAnswers, truncated;
    bool idsEqual, dictionaryCacheEqual, samplesVerified, scoresEqual,
         zeroReuse, noSwapouts, hostAttested, researchOnly;
};

inline constexpr std::array<Profile, 2> profiles{{
    Profile{
        "Apple M5 Pro", "AC Power", 48ULL << 30,
        8192, 2048, 64,
        "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1",
        "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440",
        Route{"ref", "70faba9ee151902c37f93def76cbeda4416b160cadd8e66b02998c8e7bd26678", "f754bccbde835f5fc03f18f06309cfbdb95b08a3ee933634119aafe3e4e9e21f"},
        Route{"m5extended", "e5b7fe3ac30946abd6b78c2826e7533262f7d9c694cec8ea3ae860b21bd68598", "f6b70758586cb390029e2f691dac02c21737267c9a6aaa3a90f26d0544544ce7"},
        "e9776a2af73be234f1dc85e610fa0f703c9e837fb86017342c878844f63603de",
        Workload{"887661c06a442b13ea74033cc8c9d286e40233a7c79b7399e0e051d21fa09314", "90def302aaf7e60d5eacadba465253217ec4a0130085460d0d271bf58500f4e1"},
        Workload{"1a3dc6256bbe3990acf7357563f43d2f39d70fa807e061311d38498ff4bdd286", "1c90102fc642bb58d03dfe65b2da154dc8f662b1173e9162525ed37c909ebfde"},
        41281894083ULL, 33018388333ULL, 10229449760ULL,
        10236822584ULL, 448266240ULL,
        2, 4, 4, 40, 33,
        15, 16, 2, 0,
        true, true, true, true, true, true,
        false, true,
    },
    Profile{
        "Apple M5 Pro", "AC Power", 48ULL << 30,
        32704, 2044, 64,
        "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1",
        "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440",
        Route{"ref", "70faba9ee151902c37f93def76cbeda4416b160cadd8e66b02998c8e7bd26678", "f754bccbde835f5fc03f18f06309cfbdb95b08a3ee933634119aafe3e4e9e21f"},
        Route{"m5attnl", "006a365cd236952c435df5f3f3c594926e0ac4d53f769ee20081894c6840743f", "da547cf7ff3dcb4a6412e174cc23c6f99a51b4290439ef54c3b90a38c0868116"},
        "47bcc7e92650de450fd13185f380d0e32510d39b6cdd9d7cabdd03a26eb539af",
        Workload{"05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69", "e90ea22d1a7d43c26926fe4a8f53f1033794b1be5f1a492396b1c12d97121e80"},
        Workload{"229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8", "5bd4d1c7e7a83f2dcc3cfe4741fa73fee05f85a591e92dbcfa0b64e335f3171e"},
        217022025876ULL, 180365049249ULL, 11757569056ULL,
        11488494624ULL, 1557135360ULL,
        2, 4, 4, 177, 151,
        4, 16, 0, 2,
        true, true, true, true, true, true,
        false, true,
    },
}};
} // namespace osc::evidence
