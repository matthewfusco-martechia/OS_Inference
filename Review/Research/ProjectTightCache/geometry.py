"""Cold affine4 geometry. All sizes are logical bytes. No allocation or model."""
import json

PAGE = 16384
ROW = 40*8*2*(64+4+4)
CHAT = 2560*ROW
CEILING = 2560<<20
WIDTHS = {8192:2048,32704:2044}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def round_rows(total):
    return ((total+511)//512)*512


def walk(n,capacity):
    """Prompt writes and native commands with the two-step lookahead and ring."""
    require(type(n) is int and n in WIDTHS and type(capacity) is int and
            capacity%512==0 and n+64<=capacity<=131072,"minimum aligned reservation")
    width = WIDTHS[n]
    cursor = 0
    for block in [width]*(n//width-1)+[width-1,1]:
        require(cursor<=capacity-block,"MLX expansion")
        cursor += block
    require(cursor==n,"held token")
    queued = 0
    live,positions = {},[]
    for i in range(63):
        while queued<63 and queued<i+2:
            slot = queued%3
            pos = n+queued
            require(slot not in live and pos+1<=capacity,"ring collision or append out of bounds")
            live[slot] = pos
            positions.append(pos)
            queued += 1
        require(len(live)<=2 and live.pop(i%3)==cursor,"native FIFO")
        cursor += 1
    require(not live and positions==list(range(n,n+63)) and cursor==n+63,"wrong active offset")
    sizes = [8*capacity*b for b in (64,4,4)]*80
    require(len(sizes)==240 and sum(sizes)==capacity*ROW and all(s%PAGE==0 for s in sizes),"plane alignment")
    # Max address in either packed append or historical read. The earlier
    # tokens and heads are bounded by monotonic row-major addressing.
    final = 7*capacity+positions[-1]
    for width in (4,64):
        require((final+1)*width<=8*capacity*width<1<<32,"last head extent")
    return dict(pitch=capacity,allocated=capacity*ROW,active=cursor*ROW,active_rows=cursor,
                last_write=positions[-1],spare_rows=capacity-cursor,code_plane=sizes[0],
                metadata_plane=sizes[1],chat_protected=CHAT,projected_kv=capacity*ROW+CHAT,
                kv_margin=CEILING-capacity*ROW-CHAT)


def model(n):
    tight = walk(n,round_rows(n+64))
    original = walk(n,round_rows(n+64+1024))
    require(tight["pitch"]-512<n+64 and original["allocated"]-tight["allocated"]==45<<20,"minimality")
    # An otherwise-identical second prompt extends the complete original
    # prompt by 512 IDs, including the prior reply, then requests 64 more.
    total = n+512+64
    require(tight["pitch"]<total<=original["pitch"],"follow-up example")
    grown = round_rows(total+1024)
    return dict(stock=original,tight=tight,saved_allocated=original["allocated"]-tight["allocated"],
                continuation_example=dict(next_prompt=n+512,outputs=64,keep=n+63,
                    stock_pitch=original["pitch"],grown_pitch=grown,
                    extra_after_growth=(grown-original["pitch"])*ROW,
                    logical_prefix_read_and_write=2*(n+63)*ROW))


if __name__=="__main__":
    print(json.dumps({n:model(n) for n in WIDTHS},indent=2))
