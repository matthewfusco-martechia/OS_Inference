// Generated from verified timed AC-02 tickets. No diagnostic slots.
#pragma once
#include "ColdAdmission.h"
namespace osc::research::cold {
struct Slot { unsigned slot, profile; bool current, logbook; Text ticket; Bytes peak, rss; };
inline constexpr std::array<Slot,16> slots{{
    Slot{2, 0, false, false, "93de7e7ec0d62f67bfcf7c5c23a86ed32b9961c39454293b662058e471c2de9d", 10192667776ULL, 135036928ULL},
    Slot{3, 0, true, false, "37b3cd9a5d00048f3d6bc7bc2a346e4e4fb4cf33d277bcc2f28343e14e375948", 10223240344ULL, 165937152ULL},
    Slot{4, 0, true, true, "7bbb7114cd933ecc4879b43970453c662535bcb7634f10c2e0908420086398ef", 10223862984ULL, 166297600ULL},
    Slot{5, 0, false, true, "15ceadcf2e46a9eb22c1fc11daae6ab952bc7137c7e897a5da51ca776ca83788", 10193126504ULL, 135512064ULL},
    Slot{6, 0, true, false, "909a8ca77a0cbf6b0feedc352898adf26d78b79c4222e25b0db3b3cbdb60f19e", 10229449760ULL, 171753472ULL},
    Slot{7, 0, false, false, "0cf54cbfb1cf8d070413e802f3bff2581f78b111b78b9db5aefe9bed3834069a", 10201187480ULL, 143491072ULL},
    Slot{8, 0, false, true, "8a24b19d2aea0a4195c1103df63444ab353c96da4a9b70a6868b492535aed037", 10236822584ULL, 144080896ULL},
    Slot{9, 0, true, true, "773219bdd4e9266237c0e922daf64866f62f101a1cf3edadef493d84b120d976", 10223617176ULL, 166133760ULL},
    Slot{12, 1, false, false, "9c88f25acd68622df0572e5d0789e7bd41724884cac9813bf5c0160b1830f479", 11479991376ULL, 135249920ULL},
    Slot{13, 1, true, false, "0d4181f68bea8308863a83a05bd65098800cc3ba3c545723683081e75b779e23", 11739563088ULL, 172343296ULL},
    Slot{14, 1, true, true, "bfd0934ed176d4677df0ddcc276ded232277a244a048e6b49f042b8d8cb0a76f", 11739513960ULL, 172212224ULL},
    Slot{15, 1, false, true, "65b40b3dc49978bc420a3bdb6417ff38233f14a6c14fdfff62804a096cf5511a", 11487446120ULL, 143736832ULL},
    Slot{16, 1, true, false, "8701bd3e546f291cd461717a312c2b3095c8d280bd499da9224b18c65ee05a42", 11738989672ULL, 172195840ULL},
    Slot{17, 1, false, false, "f1fb34a5475aece21a3856a946994a14aec7941ae4ab90a8a1c5015bdc1423da", 11480941576ULL, 136265728ULL},
    Slot{18, 1, false, true, "1f0894922879fc327e79cb7ff53bc1c7b9160c80657a87e902c2c47c1d05d761", 11488494624ULL, 143720448ULL},
    Slot{19, 1, true, true, "b4f449069bedc7293e1e8473329935940a1f0bcd9f51e251ec3d9ad2f9c8f4b7", 11757569056ULL, 180830208ULL},
}};
} // namespace osc::research::cold
