// Physical RHS layout, K rows by N independent output columns.
    const auto initStart=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    Buffer denseW=alloc(k*n/2), denseS=alloc(groups*n*2), denseB=alloc(groups*n*2);
    const auto initAllocated=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    auto wKN=dataOf<uint8_t>(denseW);
    auto sGN=dataOf<uint16_t>(denseS), bGN=dataOf<uint16_t>(denseB);
    require(n%2==0 && k%64==0 && k>=128,"dimensions");
    // Pair two adjacent output columns. Never interpret a scale as a float.
    for (unsigned g=0;g<groups;++g) {
        for (unsigned col=0;col<unsigned(n);col+=2) {
            for (unsigned lane=0;lane<2;++lane) {
                sGN[g*n+col+lane]=sc[(col+lane)*groups+g];
                bGN[g*n+col+lane]=bi[(col+lane)*groups+g];
            }
            for (unsigned word=0;word<8;++word) {
                const unsigned at=(col*groups+g)*8+word;
                uint32_t lo=codes[at],hi=codes[at+k/8];
                for (unsigned h=0;h<8;++h) {
                    auto row=g*64+word*8+h;
                    wKN[row*(n/2)+col/2]=uint8_t((lo&15u)|((hi&15u)<<4));
                    lo>>=4; hi>>=4;
                }
            }
        }
    }
    const auto initPacked=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

    // Invert in the original flat address order. Check each 32-bit packed
    // word and both 16-bit parameter bit patterns without a scratch mirror.
    for (unsigned i=0;i<unsigned(n*k/8);++i) {
        const unsigned col=i/(k/8);
        const unsigned start=8*(i%(k/8));
        uint32_t reconstructed=0;
        for (int h=7;h>=0;--h) {
            auto flat=(start+h)*n+col;
            auto q=(wKN[flat>>1]>>((flat&1u)*4)) & 15u;
            reconstructed=(reconstructed<<4)|q;
        }
        require(reconstructed==codes[i],"code inverse");
    }
    for (unsigned i=0;i<groups*n;++i) {
        const unsigned transposed=(i%groups)*n+i/groups;
        require(sc[i]==sGN[transposed] && bi[i]==bGN[transposed],"metadata inverse");
    }
    const auto initChecked=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    auto packedIdentity=[&]() -> NSArray* {
        require(intact(denseW) && intact(denseS) && intact(denseB),"contiguous guard");
        return @[hashWords(denseW),hashWords(denseS),hashWords(denseB)];
    };
    guards();
    require([before isEqualToArray:digests()],"source changed");
    NSArray *packedBefore=packedIdentity();
    emit(@{@"reordered":packedBefore,@"code_words":@(n*k/8),@"bf16_words":@(2*groups*n),
           @"new_bytes":@(n*k/2+4*groups*n),@"alloc_ns":@(initAllocated-initStart),
           @"pack_ns":@(initPacked-initAllocated),@"inverse_ns":@(initChecked-initPacked)});
    const auto bindStart=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
