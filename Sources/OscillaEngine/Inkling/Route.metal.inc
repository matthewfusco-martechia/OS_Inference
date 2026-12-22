// One SIMD group per token, four candidates per lane. Tie-break by the
// smallest global expert ID. Selected weights use unbiased scores.
uint lane=thread_index_in_simdgroup;
float v[4];
for(uint i=0;i<4;i++) {
    uint e=lane+32*i;
    v[i]=scores[e]+float(bias[e]);
}
uint id=0;
for(uint pick=0;pick<8;pick++) {
    float best=simd_max(max(max(v[0],v[1]),max(v[2],v[3])));
    uint local_id=128;
    for(uint i=0;i<4;i++)
        if(v[i]==best) local_id=min(local_id,lane+32*i);
    uint winner=min(simd_min(local_id),127u);
    if(lane==pick) id=winner;
    for(uint i=0;i<4;i++) if(lane+32*i==winner) v[i]=-INFINITY;
}
float raw=lane<8 ? scores[id] : 0.0f;
float denom=simd_sum(raw)+1e-20f;
if(lane<8) {
    out_ids[lane]=id;
    out_w[lane]=(raw/denom)*8.f;
}
