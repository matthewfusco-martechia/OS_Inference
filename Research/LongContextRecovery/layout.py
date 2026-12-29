"""Fixed complete-layer layout and a small bit-exact CPU layout oracle."""
from math import ceil

HEADS, DIM, LAYERS = 8, 128, 40
N, LIMIT = 32704, 64
PITCH = 33792
PAGE = 16384
CAP = 2560 << 20
PROCESS_CAP = 12 << 30
FUTURE = 2560
# Center of each ten-layer block, tie toward its higher zero-based index.
SELECTED = tuple(range(5, LAYERS, 10))
AFFINE = (64,8,8,64,4,4)
DENSE = (64,8,8,256,0,0)
CONTROL, PROFILE = "k32", "k32-vbf4"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def strides(profile,layer):
    require(profile in (CONTROL,PROFILE) and type(layer) is int and 0<=layer<LAYERS,"layer/profile")
    return DENSE if profile==PROFILE and layer in SELECTED else AFFINE


def ledger(count=len(SELECTED)):
    """A capacity sensitivity calculation. Only the four preselected layers have a source path."""
    require(type(count) is int and 0<=count<=LAYERS,"layer count")
    b = HEADS * ((LAYERS-count)*sum(AFFINE)+count*sum(DENSE))
    pitch = ceil((N+LIMIT+1024)/512)*512
    reserve = ceil((2048+256)/512)*512
    require(pitch==PITCH and reserve==FUTURE,"pitch")
    require(all((n*HEADS*x)%PAGE==0 for n in (pitch,reserve) for x in (*AFFINE,*DENSE)),"page")
    # Two full K+V temporary sets (expansion and live replacement), plus
    # two updates at the largest layer width. Reserve maximum mixed chat too.
    workspace = 2*pitch*HEADS*(2*DIM*2+sum(DENSE if count else AFFINE))
    required = b*(pitch+reserve)+workspace
    delta = b-HEADS*LAYERS*sum(AFFINE)
    # First ID comes from prompt processing. The 63 subsequent queries read N+1 .. N+63.
    decode_rows = sum(range(N+1,N+LIMIT))
    return dict(exact_layers=count,planes=6*LAYERS-2*count,bytes_per_row=b,pitch=pitch,
                active_prompt=N*b,active_final=(N+LIMIT-1)*b,persistent=pitch*b,
                future_rows=reserve,future=reserve*b,workspace=workspace,
                ceiling=CAP,required=required,headroom=CAP-required,fits=required<=CAP,
                added_persistent=pitch*delta,added_per_full_decode_sweep=decode_rows*delta)


def admit(*,profile,rows,limit,reused,shared,allocated,kv_budget):
    """Research only. Refuse a warm session, changed capacity, or unrecorded fallback."""
    require(profile in (CONTROL,PROFILE) and shared is False,"scope")
    require(all(type(v) is int for v in (rows,limit,reused,allocated,kv_budget)) and
            (rows,limit,reused,allocated)==(N,LIMIT,0,0),"fresh singleton reader")
    plan = ledger(0 if profile==CONTROL else len(SELECTED))
    require(plan["required"]<=kv_budget<=CAP,"budget")
    return plan


def address(head,row,column,pitch=PITCH):
    require(type(pitch) is int and 0<pitch<=PITCH and
            all(type(v) is int and 0<=v<n for v,n in ((head,HEADS),(row,pitch),(column,DIM))),"coordinate")
    return ((head*pitch+row)*DIM+column)*2


def check_maps(profile,maps):
    """Model the native six-descriptor validation. Empty slots have no mapping."""
    require(len(maps)==6*LAYERS,"descriptor count")
    spans=[]
    for i,(base,size) in enumerate(maps):
        want=HEADS*PITCH*strides(profile,i//6)[i%6]
        require(type(size) is type(base) is int and size==want,"extent")
        if not want:
            require(base==0,"unused V coefficient")
            continue
        require(base>0 and base%PAGE==0 and base+size<1<<64,"address")
        spans.append((base,base+size))
    spans.sort()
    require(all(x[1]<=y[0] for x,y in zip(spans,spans[1:])),"overlap")
    return sum(end-base for base,end in spans)


def append(values,row,pitch=PITCH):
    """Scatter one row as the 16 SIMD groups with group.y == 2 in Metal."""
    address(0,row,0,pitch)
    require(len(values)==HEADS*DIM and all(type(v) is int and 0<=v<65536 and
            v & 0x7f80 != 0x7f80 for v in values),"finite BF16 words required")
    writes={}
    for group in range(2*HEADS):
        for lane in range(32):
            src = group*64 + lane*2
            dst = ((group//2)*pitch+row)*128 + (group%2)*64 + lane*2
            for j in (0,1):
                require(2*(dst+j)==address(group//2,row,src%128+j,pitch),"layout")
                writes[2*(dst+j)] = values[src+j]
    require(len(writes)==len(values),"collision")
    return writes


def read_lane(memory,head,row,lane,pitch=PITCH):
    require(type(lane) is int and 0<=lane<32,"lane")
    return tuple(memory[address(head,row,lane*4+i,pitch)] for i in range(4))
