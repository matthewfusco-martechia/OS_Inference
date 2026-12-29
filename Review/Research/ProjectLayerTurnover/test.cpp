#include "Turnover.h"
#include "ColdSlots.h"
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <thread>

using namespace osc::research;
using namespace osc::research::turnover;
namespace {
unsigned checks = 0;
void expect(bool test, int line) {
    if (!test) {
        std::cerr << "failed check " << line << '\n';
        std::abort();
    }
    ++checks;
}
#define CHECK(x) expect((x), __LINE__)
// Same two hypothetical inputs as the preceding arithmetic test.
#include "Inputs.h"

struct StopPoint final : Hook {
    std::mutex lock;
    std::condition_variable cv;
    Point point;
    unsigned layer;
    bool arrived=false, done=false;
    StopPoint(Point p, unsigned i) : point(p), layer(i) {}
    void pause(Point p, unsigned i) noexcept override {
        if (point!=p || layer!=i) return;
        std::unique_lock<std::mutex> guard(lock);
        arrived=true;
        cv.notify_all();
        if (!cv.wait_for(guard,std::chrono::seconds(3),[&]{return done;})) std::abort();
    }
    void wait() {
        std::unique_lock<std::mutex> guard(lock);
        CHECK(cv.wait_for(guard,std::chrono::seconds(3),[&]{return arrived;}));
    }
    void proceed() {
        std::lock_guard<std::mutex> guard(lock);
        done=true;
        cv.notify_all();
    }
};

void cleaned(Fixture& f, const Snapshot& grant) {
    if (!f.report().retired) CHECK(f.retire(grant));
    auto report=f.report();
    CHECK(report.retired && report.heldFull==0 && report.live==cold::chat/scale);
    CHECK(report.chatOK && report.chargedFull==cold::chat);
    CHECK(report.allocated==report.destroyed+1); // just the protected chat remains
    CHECK(!f.retire(grant));
}

void success(const Inputs& t, Limits bound) {
    Fixture f(t.r,t.s,bound);
    const auto& old=t.initial;
    const auto& next=t.next;
    auto initial=f.report();
    CHECK(initial.priorIntact && initial.chatOK && initial.allocated==241);
    CHECK(f.read(old)==Result::Old && f.read(next)==Result::Denied);
    auto wrong=next;
    ++wrong.binding.owner;
    CHECK(f.migrate(wrong)==Result::Denied);
    CHECK(!f.cancel(wrong) && !f.retire(wrong));
    wrong=next;
    wrong.surrendered=false;
    CHECK(f.migrate(wrong)==Result::Denied);
    wrong=next;
    wrong.prefixVerified=false;
    CHECK(f.migrate(wrong)==Result::Denied);
    wrong=next;
    ++wrong.binding.generation;
    CHECK(f.migrate(wrong)==Result::Denied && !f.revoke(wrong));
    wrong=next;
    ++wrong.binding.lease;
    CHECK(f.migrate(wrong)==Result::Denied && !f.retire(wrong));
    wrong=next;
    wrong.now=t.s.expiresNs;
    CHECK(f.migrate(wrong)==Result::Denied);
    wrong=next;
    wrong.authorized=false;
    CHECK(f.migrate(wrong)==Result::Denied && !f.revoke(wrong));
    CHECK(f.report().allocated==241);
    CHECK(f.migrate(next)==Result::New);
    CHECK(f.read(old)==Result::Denied && f.read(next)==Result::New);
    CHECK(f.migrate(next)==Result::Denied && !f.cancel(next));
    const auto r=f.report();
    CHECK(r.allocated==481 && r.destroyed==240 && r.releases==40);
    CHECK(!r.nonstarts && !r.priorIntact && r.chatOK);
    CHECK(r.peak*scale==bound.kv);
    CHECK(r.checked==((t.r.kv.prompt_tokens+63)/scale)*cold::row);
    CHECK(r.live*scale==r.heldFull+cold::chat && r.chargedFull==r.live*scale);
    std::cout << t.r.kv.prompt_tokens << ' ' << r.checked << ' ' << r.peak << ' ' << r.live;
    for (unsigned i=0;i<layers;++i)
        std::cout << ' ' << r.before[i] << ' ' << r.overlap[i] << ' ' << r.after[i];
    std::cout << '\n';
    CHECK(f.revoke(next) && f.read(next)==Result::Denied);
    CHECK(f.report().chargedFull==r.chargedFull);
    cleaned(f,next);
    --bound.kv;
    Fixture small(t.r,t.s,bound);
    CHECK(small.migrate(next)==Result::Deferred && small.report().allocated==241);
    CHECK(small.migrate(next)==Result::Denied);
    CHECK(small.read(old)==Result::Old && small.report().priorIntact);
    cleaned(small,next);
}

void faults(const Inputs& t, Limits bound) {
    for (unsigned at : {0u,19u,39u}) {
        for (auto fault : {Fault::PartialAllocation,Fault::Copy,Fault::Padding,Fault::Alias}) {
            Fixture f(t.r,t.s,bound);
            const auto result=f.migrate(t.next,fault,at);
            auto r=f.report();
            CHECK(r.chatOK && r.peak*scale<=bound.kv && r.live*scale==r.chargedFull);
            CHECK(r.nonstarts==(fault==Fault::PartialAllocation ? 3u : 0u));
            CHECK(r.priorIntact==(at==0));
            CHECK(result==(at ? Result::Invalidated : Result::Preserved));
            CHECK(f.read(t.next)==(at ? Result::Empty : Result::Denied));
            if (!at) CHECK(f.read(t.initial)==Result::Old);
            CHECK(f.migrate(t.next)==Result::Denied);
            if (fault==Fault::Alias) {
                CHECK(!f.retire(t.next));
                const auto held=f.report();
                CHECK(!held.retired && held.heldFull==(t.r.allocated-45*MiB)/layers);
                CHECK(held.allocated-held.destroyed==7); // all six planes held, plus chat
                CHECK(held.chargedFull==held.heldFull+cold::chat);
                f.releaseTestAlias();
                CHECK(f.report().chargedFull==held.chargedFull); // requires explicit retry
            }
            cleaned(f,t.next);
        }
    }
}

void races(const Inputs& t, Limits bound) {
    for (bool revoke : {false,true}) {
        Fixture f(t.r,t.s,bound);
        StopPoint point(Point::Reading,0);
        Result seen=Result::Empty;
        std::thread reader([&]{seen=f.read(t.initial,&point);});
        point.wait();
        CHECK(f.migrate(t.next)==Result::Busy && !f.retire(t.next));
        if (revoke) CHECK(f.revoke(t.next));
        point.proceed();
        reader.join();
        CHECK(seen==(revoke ? Result::Denied : Result::Old));
        CHECK(f.report().allocated==241);
        CHECK(f.migrate(t.next)==(revoke ? Result::Denied : Result::New));
        cleaned(f,t.next);
    }
    for (unsigned i : {0u,19u,40u}) {
        for (unsigned action : {0u,1u,2u}) {
            Fixture f(t.r,t.s,bound);
            StopPoint point(i==40 ? Point::BeforePublish : Point::Copied,i);
            Result result=Result::Empty;
            std::thread mover([&]{result=f.migrate(t.next,Fault::None,0,&point);});
            point.wait();
            CHECK(f.read(t.next)==Result::Busy && f.read(t.initial)==Result::Busy);
            CHECK(f.migrate(t.next)==Result::Busy && !f.retire(t.next));
            CHECK(!f.cancel(t.initial));
            if (action==1) CHECK(f.cancel(t.next) && !f.cancel(t.next));
            if (action==2) CHECK(f.revoke(t.next) && !f.revoke(t.next));
            point.proceed();
            mover.join();
            if (!action) {
                CHECK(result==Result::New && f.read(t.next)==Result::New);
            } else if (!i && action==1) {
                CHECK(result==Result::Preserved && f.read(t.initial)==Result::Old);
            } else {
                CHECK(result==Result::Invalidated && f.report().retired);
                CHECK(f.read(t.next)==(action==2 ? Result::Denied : Result::Empty));
            }
            CHECK(f.migrate(t.next)==Result::Denied);
            CHECK(f.report().chatOK && f.report().peak*scale<=bound.kv);
            cleaned(f,t.next);
        }
    }
}
}

int main() {
    for (const auto& slot : cold::slots) {
        if (slot.slot!=3 && slot.slot!=13) continue;
        Inputs t(slot);
        t.next.surrendered=true;
        Limits bound=normal;
        bound.kv=slot.slot==3 ? 599851008 : 1736441856;
        success(t,bound);
        faults(t,bound);
        races(t,bound);
    }
    std::cout << "checks " << checks << '\n';
}
