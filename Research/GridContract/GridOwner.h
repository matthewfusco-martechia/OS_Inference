#ifndef OSC_GRID_OWNER_H
#define OSC_GRID_OWNER_H

// Shared scalar C++17 / Metal index translation. No kernel or memory accesses.
// role 0 rejects, 1 attention, 2 gate, 3 up, 4 paired gate/up activation.
// Pass (tileX,tileY,0) to the corresponding helper. For role 1 tileX
// remains absolute within the chunk. Projection tileY is always local.
struct OscGridOwner {
    unsigned int role, tileX, tileY, row, rows, column, channels;
};

static inline OscGridOwner osc_grid_owner(
    unsigned int n, unsigned int past, unsigned int qL, unsigned int kL,
    unsigned int baseTile, unsigned int postRows, unsigned int attentionRows,
    unsigned int ordinal) {
    const unsigned int width = n == 8192u ? 2048u : 2044u;
    const unsigned int origin = 64u * baseTile;
    if ((n != 8192u && n != 32704u) || past < width || past >= n ||
        past % width != 0u || qL != width - (past + width == n ? 1u : 0u) ||
        kL != past + qL || (baseTile != 8u && baseTile != 16u && baseTile != 24u) ||
        postRows != 512u || attentionRows != (baseTile == 24u ? qL - origin : 512u) ||
        ordinal >= 4672u) {
        return OscGridOwner{0u, 0u, 0u, 0u, 0u, 0u, 0u};
    }
    // 320 / 4672 = 5 / 73. The sole branch predicate is group-uniform.
    const unsigned int t = ordinal * 5u / 73u;
    if ((ordinal + 1u) * 5u / 73u != t) {
        const unsigned int head = t / 8u;
        const unsigned int y = t % 8u;
        const unsigned int left = attentionRows - 64u * y;
        return OscGridOwner{1u, baseTile + y, head, 64u * y,
                            left < 64u ? left : 64u, head * 128u, 128u};
    }
    const unsigned int p = ordinal - t;
    const unsigned int role = n == 32704u ? 4u : (p < 2176u ? 2u : 3u);
    const unsigned int widthN = role == 4u ? 32u : 64u;
    const unsigned int cols = 17408u / widthN;
    const unsigned int pos = role == 3u ? p - 2176u : p;
    const unsigned int y = (pos / (4u * cols)) * 4u + (pos & 3u);
    const unsigned int x = (pos / 4u) % cols;
    return OscGridOwner{role, x, y, y * 64u, 64u, x * widthN, widthN};
}

#endif
