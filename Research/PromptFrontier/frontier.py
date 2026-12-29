"""Offline precedence and rate falsifier. No job, model, hardware or timing API."""
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
PLAN="Research/BlockCost/plan.py"
BUDGET="Research/ArchitectureBudget/decision.py"
PINS={
    PLAN:"9dc1f12b71a9790c29dd5d371c3fbd89970309b7d559da286b7d15c4cd4a91df",
    BUDGET:"0b17eb216f4d9330a72c3fa5da8ac7524168d1040379294cd6f219beaf751351",
    "Research/ReaderWave/source.py":"ac394d87ea3a42593f2e73cb494d99ba5b9146ad014ef8b0916ba19fa5c5f29a",
    "Research/PromptCandidate/README.md":"f72725e4188b991d9589106dfcecb182c54e6c765ed8fc9eb7e3e553839bf402",
    "Review/Research/ProjectRequestSchedule/README.md":"a60ce2cce0ca307ff378dcd6391e66175d7e4947d028ca101f902667cfc58ca4",
    "Review/Research/ProjectBlockBudget/README.md":"ea6daf3d7ae2ba80434a7869ef2b37d544615a25c19a2615eac7029581295954",
    "Review/Research/ProjectOverlapCeiling/README.md":"4843fb0e91541dd083ddb411d9bed9474783015aa393ccabe0d1a13886af059e",
    "Review/Research/ProjectDualStream/README.md":"46acde622851e332264062a2b143061868a986ccce02d12a1ad7af5d37053cbc",
}
WIDTH={8192:2048,32704:2044}
PS=10**12
H,F=5120,17408
STEP=(4,5,7,9) # A,O,G,D. Leave norm, residual and standalone short SiLU charged.
START=(0,)*4
END=(4,)*4
READER=(1,2,5,8,2,5,8,2,5,8,2,4,8)
DIAGONAL=(1,3,7,15,14,12,8)
MODES=("independent","projections_shared","hot","hot_shared","dual_shared")


def need(ok):
    if not ok: raise ValueError("source, geometry or schedule")


def public(root=ROOT):
    for key,pin in PINS.items():
        f=root/key
        need(f.resolve()==f and f.is_file() and sha256(f.read_bytes()).hexdigest()==pin)
    b,a=[runpy.run_path(str(root/k)) for k in (PLAN,BUDGET)]
    checked=b["report"](root/"Review")
    data=a["load"](root)
    need(checked["controls"]==a["PLAN"] and checked["dispatch"] is False)
    return b,a,data


def panels(n,c):
    need(type(n) is int and n in WIDTH and type(c) is int and 0<c<n//WIDTH[n])
    start=c*WIDTH[n]
    m=min(WIDTH[n],n-1-start)
    # Keep the original live seam and absolute last visible key. Round to a
    # full 32-key slab. Charge complete Q tiles even for partially live tails.
    slabs=tuple((start+min(q+64,m)+31)//32 for q in range(0,m,64))
    sizes=(512,512,512,m-1536)
    need(len(slabs)==32 and sizes[-1] in (507,508,511,512))
    useful=tuple(rows*(2*(start+512*i)+rows+1)//2 for i,rows in enumerate(sizes))
    need(sum(useful)==m*(2*start+m+1)//2)
    return sizes,slabs,useful


def edges(s,ragged=False,width=4):
    # Bit 0 is one entire attention band, bit 1 O, bit 2 gate/up, bit 3 down.
    # Every dependency must already have completed before entering this grid.
    can=sum(1<<i for i,v in enumerate(s) if v<(s[i-1] if i else width))
    for mask in range(1,16):
        if mask & ~can: continue
        if ragged and mask&(mask-1) and any(
                s[i]==width-1 and mask>>i&1 for i in (1,2,3)):
            continue
        yield mask,tuple(v+(mask>>i&1) for i,v in enumerate(s))


@lru_cache(None)
def network(ragged=False,width=4):
    need(type(width) is int and 1<=width<=4)
    states=sorted([v[::-1] for v in combinations_with_replacement(range(width+1),4)],key=sum)
    return {s:tuple(edges(s,ragged,width)) for s in states}


def count(graph):
    counts={START:1}
    for s,steps in graph.items():
        for _,v in steps: counts[v]=counts.get(v,0)+counts[s]
    return counts[next(reversed(graph))]


def route(masks,ragged=False):
    s=START
    result=[]
    for k in masks:
        need(type(k) is int and k in dict(network(ragged)[s]))
        result.append((s,k))
        s=dict(network(ragged)[s])[k]
    need(s==END)
    return result


def best(graph,cost):
    """Minimum summed wave cost, with fewer waves breaking exact ties."""
    dist={START:(0,0)}
    for s,steps in graph.items():
        total,length=dist[s]
        for mask,v in steps:
            cand=(total+cost[s,mask],length+1)
            if v not in dist or cand<dist[v]: dist[v]=cand
    return dist[next(reversed(graph))]


def freeflow(A,P,shared):
    """Barrier-free optimistic per-band release, one server per role.
    P is a sequence of constant per-band costs. Same projection lane combines P.
    """
    need(A and len(P)==3 and min(*A,*P)>0 and list(A)==sorted(A))
    chain=sum(P)
    bottleneck=chain if shared else max(P)
    return max(A[0]+chain+(len(A)-1)*bottleneck,sum(A)+chain)


def pressure(n,c,masks):
    """Disjoint live payload scenario. No inferred allocator or physical bound."""
    widths,_,_=panels(n,c)
    prefix=[sum(widths[:i]) for i in range(5)]
    # Final concatenation has both the four parts and the joined result.
    peak=tapped=4*H*prefix[-1]
    for s,k in route(masks):
        a,o,g,d=[prefix[i] for i in s]
        live=2*(H*((a-o)+(o-g)+(o-d)+d)+F*(g-d))
        a,o,g,d=[widths[v] if k>>i&1 else 0 for i,v in enumerate(s)]
        outputs=2*(H*(a+3*o+2*d)+F*g*(3 if n==8192 else 1))
        peak=max(peak,live+outputs)
        tapped=max(tapped,live+outputs+4*(H*(o+d)+2*F*g))
    return dict(compact=peak,with_wave_taps=tapped)


def demand(n,c,z):
    rows,slabs,useful=panels(n,c)
    rate=z["rates"]
    hot=[2/(1/rate["qk_chain4096"]+1/rate["pv_chain4096"]),
         rate["proj5120"],rate["proj5120"],rate["down17408"]]
    # Operator measurements used useful work. Isolated hot helpers used
    # actual issued products. Keep the denominators separate.
    post=(2*H*H,4*H*F,2*H*F)
    issued=[(4*H*64*32*sum(slabs[i*8:i*8+8]),*(512*v for v in post)) for i in range(4)]
    valid=[(4*H*useful[i],*(rows[i]*v for v in post)) for i in range(4)]
    # Each role can occupy a different band. Do not apply the ragged A width
    # to the preceding projection, or count a masked row as useful work.
    prices={}
    for s,steps in network().items():
        for k,_ in steps:
            items=[i for i in range(4) if k>>i&1]
            prices[s,k]=(sum(issued[s[i]][i] for i in items),
                         round(sum(issued[s[i]][i]/hot[i] for i in items)),
                         round(sum(valid[s[i]][i] for i in items)/z["dual_tops"]))
    return prices,sum(map(sum,issued)),sum(map(sum,valid))


def wave_cost(costs,slabs,prices):
    a,o,g,d=costs
    scale=Q(a,sum(slabs))
    attention=[round(scale*sum(slabs[i:i+8])) for i in range(0,32,8)]+[0]
    p=[round(x/4) for x in (o,g,d)]
    serial=[sum(x for i,x in enumerate(p,1) if k>>i&1) for k in range(16)]
    largest=[max([x for i,x in enumerate(p,1) if k>>i&1],default=0) for k in range(16)]
    tables=[{} for _ in MODES]
    for key,(_,hot,dual) in prices.items():
        s,k=key
        t=attention[s[0]] if k&1 else 0
        free,shared=max(t,largest[k]),max(t,serial[k])
        if not k&(k-1): hot=dual=0 # grant singleton waves their old service time
        for table,v in zip(tables,(free,shared,max(free,hot),max(shared,hot),max(shared,dual))):
            table[key]=v
    return dict(zip(MODES,tables))


def rounded(v): return round(float(v),6)


def calculate(root,n,b,a,data):
    z=a["service"](data,n)
    t=z["profile"]["profile_s"]
    current,original=z["c"],z["o"]
    factor=current/t*1000  # one ns on the diagnostic scale, in AC-projected ps
    records=b["read"](b["COMMANDS"].format(n),root/"Review")["rows"]
    costs={tuple(r[:3]):(r[8]-r[7])*factor for r in records}
    union=b["partitions"](records)
    def coverage(history):
        low,high=b["fraction"](union,t*10**9,set(STEP),history)
        return round(low*current*PS),round(high*current*PS)
    low,high=coverage(True)
    all_hi=coverage(False)[1]
    modes={name:[0,0,0,0] for name in MODES}
    no_fill=any_chunk=both=singles=issued=useful=0
    no_joins=[0]*4
    flowing=[0,0]
    edges_only=eclipsed=blocks=0
    thresholds=[]
    old,diagonal=route(READER),route(DIAGONAL)
    for c,m in enumerate(z["g"]["chunks"]):
        if c:
            widths,slabs,_=panels(n,c)
            need(sum(widths)==m)
            prices,padded,valid=demand(n,c,z)
            issued+=39*padded
            useful+=39*valid
        for layer in range(39):
            times=[costs[c,layer,i] for i in STEP]
            any_chunk+=max(times)
            for k,value in enumerate(times): no_joins[k]+=value
            if not c: continue
            blocks+=1
            no_fill+=max(times)
            att,op,gp,dp=times
            service=[att*v/sum(slabs) for v in slabs]
            for j in range(2):
                flowing[j]+=freeflow(service,[op/32,gp/32,dp/32],bool(j))
            table=wave_cost(times,slabs,prices)
            for name,values in table.items():
                reader=sum(values[key] for key in old)
                diag=sum(values[key] for key in diagonal)
                optimum=best(network(),values)[0]
                safe=best(network(m<2048),values)[0]
                need(optimum<=safe<=reader and optimum<=diag)
                if name=="projections_shared":
                    eclipsed+=int(all(values[s,k]==values[s,4] for s,k in old if k==5))
                    edges_only+=int(reader>optimum)
                for j,v in enumerate((reader,diag,optimum,safe)): modes[name][j]+=v
            for s,k in diagonal:
                f=table["independent"][s,k]
                if not k&(k-1): singles+=f
                else:
                    work=prices[s,k][0]
                    thresholds.append((Q(f,PS),Q(work,PS)))
                    both+=work
    need(blocks==(len(z["g"]["chunks"])-1)*39 and len(thresholds)==5*blocks)
    need(0<no_fill<=flowing[0]<=flowing[1] and no_fill<=any_chunk)
    total=sum(z["g"]["chunks"][1:])
    # Include the live triangle in every changed chunk, not only its prefix.
    changed=z["g"]["causal_pairs"]-WIDTH[n]*(WIDTH[n]+1)//2
    need(useful==39*(4*H*changed+total*sum(a["POST"])))
    def saving(ps,base=high): return rounded((base-ps)/PS)
    def pct(ps): return rounded(100*Q(ps,PS)/current)
    def result(prior,diag,opt,safe):
        return dict(offline_best_saving_s=[saving(opt,low),saving(opt)],
                    diagonal_saving_s=[saving(diag,low),saving(diag)],
                    prior_map_saving_s=[saving(prior,low),saving(prior)],
                    best_increment_vs_prior_pct_current=pct(prior-opt),
                    tail_solo_increment_pct_current=pct(prior-safe))
    goals={}
    for name,gap in z["need"].items():
        budget=Q(low-singles,PS)-gap
        required=a["required_rate"](thresholds,budget)
        goals[name]=dict(saved_s_needed=rounded(gap),
                         min_mixed_issued_tops=None if required is None else rounded(required))
    charge=pressure(n,1,DIAGONAL)
    joins=4*total*H*39
    grids=7*blocks
    extra=grids-blocks*(5 if n==8192 else 4)
    # ReaderWave has 13 waves. Its last standalone short gate and up
    # require two projections, so that one wave counts twice.
    fewer=(len(READER)+int(n==8192))*blocks-grids
    # Residual, post norm, final add, plus separate short activation
    # repeated three times beyond the original. One new final join.
    graph=extra+blocks*(1+3*(3+int(n==8192)))
    hot_margin=Q(low-modes["hot"][1],PS)-z["need"]["additional3"]
    incremental=Q(modes["hot"][0]-modes["hot"][1],PS)
    join_tax=Q(joins,200*10**9)
    return dict(measured=dict(original_s=rounded(original),current_s=rounded(current),
                  profile_s=rounded(t),sampled_current_gib=rounded(z["current_peak"]),
                  dual_useful_tops=rounded(z["dual_tops"]),command_count=len(records)),
                projected_selected_s=[rounded(v/PS) for v in (low,high)],
                optimistic_saving_s=dict(all_chunks_no_joins=saving(max(no_joins),all_hi),
                  all_chunks_zero_fill=saving(any_chunk,all_hi),
                  history_zero_fill=saving(no_fill),history_32_tiles=saving(flowing[0]),
                  history_32_tiles_projections_shared=saving(flowing[1])),
                unclosed_60_s_even_all_chunks=rounded(z["need"]["original60"]-Q(all_hi-any_chunk,PS)),
                blocks=blocks,all_later_attention_fits_under_gate=eclipsed,
                blocks_where_shared_projection_can_improve=edges_only,thresholds=goals,
                history_ops=dict(useful=useful,issued=issued,mixed_diagonal_issued=both),
                scenarios={key:result(*costs) for key,costs in modes.items()},
                stress=dict(wave_payload_bytes=charge,join_bytes=joins,grids=grids,
                   extra_grids_vs_original_matrix_calls=extra,extra_graph_nodes=graph,
                   fewer_vs_reader_wave_calls=fewer,hot_diagonal_increment_s=rounded(incremental),
                   exposed_us_per_call_to_add_3pct_vs_reader=rounded(
                       (z["need"]["additional3"]-incremental)*10**6/fewer),
                   favorable_margin_above_3pct_s=rounded(hot_margin),
                   after_200GBps_join_us_per_node=rounded((hot_margin-join_tax)*10**6/graph),
                   margin_after_200GBps_join_and_50us_per_extra_grid_s=rounded(hot_margin-join_tax-Q(extra,20000)),
                   margin_after_200GBps_join_and_50us_per_extra_node_s=rounded(hot_margin-join_tax-Q(graph,20000))))


def report(root=ROOT):
    b,a,data=public(root)
    return dict(profile=a["PLAN"],direct_sources=PINS,
                dependency_inventory=sha256(json.dumps([a["PINS"],b["PINS"]],
                    sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                states=len(network()),edges=sum(map(len,network().values())),
                calendars=count(network()),calendars_solo_tail=count(network(True)),
                lengths={str(n):calculate(root,n,b,a,data) for n in WIDTH},
                authorized=False,dispatch=False,measured_candidate=False)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))
