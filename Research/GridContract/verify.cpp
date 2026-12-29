// Optional CPU-only cross-check. Stdout is a little-endian stream of owner words.
#include "GridOwner.h"
#include <climits>
#include <cstdio>

static_assert(CHAR_BIT == 8 && sizeof(unsigned) == 4, "requires 32-bit unsigned");

static bool emit(const OscGridOwner &o) {
    const unsigned v[] = {o.role, o.tileX, o.tileY, o.row, o.rows, o.column, o.channels};
    unsigned char bytes[28];
    for (unsigned i = 0; i < 28; ++i)
        bytes[i] = static_cast<unsigned char>(v[i / 4] >> (8 * (i % 4)));
    return std::fwrite(bytes, 1, sizeof(bytes), stdout) == sizeof(bytes);
}

static bool wave(unsigned n, unsigned past, unsigned m, unsigned band) {
    const unsigned base = (band + 1) * 8;
    const unsigned next = band == 2 ? m - 1536 : 512;
    const unsigned end = past + m;
    if (osc_grid_owner(n, past, m, end, base, 511, next, 0).role ||
        osc_grid_owner(n, past, m, end, base, 512, next + 1, 0).role ||
        osc_grid_owner(n, past, m, end, 0, 512, next, 0).role ||
        osc_grid_owner(n, past, m, end - 1, base, 512, next, 0).role ||
        osc_grid_owner(n, past, m, end, base, 512, next, 4672).role)
        return false;
    for (unsigned i = 0; i < 4672; ++i) {
        const auto o = osc_grid_owner(n, past, m, end, base, 512, next, i);
        // Independent inverse from the physical rectangle to the original group.
        if (o.role == 1) {
            if (o.tileX < base || o.tileX >= base + 8 || o.tileY >= 40) return false;
            const unsigned t = o.tileY * 8 + (o.tileX - base);
            if (i != ((t + 1) * 4672 - 1) / 320 ||
                o.row != 64 * (t % 8) || o.rows != (t % 8 == 7 ? next - 448 : 64) ||
                o.column != 128 * o.tileY || o.channels != 128)
                return false;
        } else {
            if (n == 8192 ? (o.role != 2 && o.role != 3) : o.role != 4) return false;
            const unsigned cols = n == 8192 ? 272 : 544;
            if (o.tileY >= 8 || o.tileX >= cols) return false;
            const unsigned p = (o.role == 3 ? 2176 : 0) +
                4 * ((o.tileY / 4) * cols + o.tileX) + o.tileY % 4;
            if (i != p * 4672 / 4352 || o.row != o.tileY * 64 || o.rows != 64 ||
                o.channels != 17408 / cols || o.column != o.tileX * o.channels)
                return false;
        }
        if (!emit(o)) return false;
    }
    return true;
}

int main() {
    // Same final-chunk-first order as the frozen operator probes.
    const unsigned lengths[] = {8192, 32704};
    for (unsigned n : lengths) {
        const unsigned width = n == 8192 ? 2048 : 2044;
        const unsigned last = n / width - 1;
        for (unsigned step = 0; step < last; ++step) {
            const unsigned chunk = step == 0 ? last : step;
            for (unsigned b = 0; b < 3; ++b)
                if (!wave(n, chunk * width, chunk == last ? width - 1 : width, b)) return 1;
        }
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
}
