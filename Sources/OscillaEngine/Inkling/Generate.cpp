#include "OscillaInkling.h"

bool osc_inkling_generate(OscInklingBackend b, uint32_t limit,
                          OscInklingEmit emit, void *user) {
    if (!b.submit || !b.read || !b.finish || !emit || !limit || limit>131072) return false;
    bool ok=true;
    uint32_t queued=0;
    for(uint32_t i=0;i<limit;++i) {
        while(queued<limit && queued<i+2) {
            if(!b.submit(b.context,queued)) { ok=false; break; }
            ++queued;
        }
        uint32_t token=0;
        if(!ok || !b.read(b.context,&token) || token>=200058) { ok=false; break; }
        if(!emit(user,token) || token==200006) break;
    }
    return b.finish(b.context) && ok;
}
