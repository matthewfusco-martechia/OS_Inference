#include "abi.h"
// Logical ticks for strict ordering. They are never elapsed-time evidence.
static uint64_t tick(void) {
    static uint64_t current=0;
    return ++current;
}

void init_trace(OscDynamicContext *t, OscVetoStep *steps, void *owner, unsigned mode) {
    *t=(OscDynamicContext){.receiver=owner, .depth=1, .uptime_ns=tick, .attempts=steps,
        .retain_cut=mode==2, .split=mode!=0, .capacity=64, .recheck=1};
}

int check_trace(const OscDynamicContext *t, unsigned ordinal, unsigned cut) {
    if (t->attempted!=t->committed+t->discarded || t->attempted>64 ||
        t->committed!=t->initial.submitted+t->resumed.submitted ||
        t->initial.waited!=t->initial.submitted || t->resumed.max_inflight>2 ||
        t->initial.max_inflight>1 || t->discarded>1) return 0;
    unsigned saves=0, takes=0;
    uint64_t last=0;
    for (unsigned i=0;i<t->attempted;++i) {
        const OscVetoStep *s=t->attempts+i;
        if (!(last<s->attempted_ns && s->attempted_ns<s->encoded_ns &&
              s->encoded_ns<s->resolved_ns) || s->blocks>3) return 0;
        last=s->resolved_ns;
        for (unsigned j=0;j<s->blocks;++j) {
            const OscYieldBlock b=s->trace[j];
            if (!(s->attempted_ns<b.ready_ns && b.ready_ns<b.commit_ns &&
                  b.commit_ns<b.completed_ns && b.completed_ns<=s->encoded_ns)) return 0;
        }
        if (s->saved_layers) {
            if (!cut || s->saved_layers!=cut || s->blocks*10!=cut || !s->discarded ||
                s->ordinal!=ordinal || s->step+1!=ordinal || s->resumed || !s->rechecked ||
                s->private_entry || s->saved_bytes!=20480+1152*cut || s->checked_bytes ||
                !(s->encoded_ns<s->carry_ns && s->carry_ns<s->resolved_ns)) return 0;
            ++saves;
        } else if (s->restored_layers) {
            if (!i || !t->attempts[i-1].saved_layers || s->restored_layers!=cut ||
                s->ordinal!=ordinal || s->step || !s->resumed || s->rechecked || s->discarded ||
                s->blocks || s->checked_bytes!=1152*cut || s->saved_bytes ||
                !(s->attempted_ns<s->carry_ns && s->carry_ns<s->encoded_ns)) return 0;
            ++takes;
        } else if (s->saved_bytes || s->checked_bytes || s->private_entry || s->carry_ns) return 0;
    }
    return saves==(cut>0) && takes==saves;
}
