#include "ProjectQueue.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace project_trial;
namespace {
constexpr uint64_t row = 46080;
constexpr Scope a{1, 7, 14, 1}, b{2, 7, 14, 1}, other{1, 8, 14, 1};
constexpr Scope model{1, 7, 15, 1}, expired{1, 7, 14, 2};
using IDs = std::vector<uint32_t>;
const IDs shortPublic(6144, 13), longPublic(30660, 13);
bool trace = false;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Failure at line " << __LINE__ << " " #condition << '\n'; \
    std::exit(EXIT_FAILURE); \
} } while (false)

Step issue(Queue& q, Id expected, Kind kind, Ceiling limit = Ceiling::normal) {
    auto s = q.next();
    if (!s || s->ticket != expected || s->kind != kind)
        std::cerr << "Expected ticket " << expected << " kind " << int(kind)
                  << ", received " << (s ? s->ticket : 0) << " kind " << (s ? int(s->kind) : -1)
                  << ", charged " << q.bytes().charged() << '\n';
    CHECK(s && s->ticket == expected && s->kind == kind && !q.next());
    const auto c = q.bytes();
    CHECK(c.charged() + (kind == Kind::chat ? 0 : Queue::reserve) <= uint64_t(limit));
    CHECK(c.chat <= Queue::reserve && (kind == Kind::chat) == bool(c.chat));
    CHECK(q.drain(s->scope, s->serial - 1) == Result::invalid);
    CHECK(q.drain(s->scope == a ? b : a, s->serial) == Result::invalid);
    CHECK(q.bytes().charged() == c.charged());
    return *s;
}

void finish(Queue& q, const Step& s, Result result, bool success = true) {
    CHECK(q.drain(s.scope, s.serial, success) == result);
    CHECK(q.drain(s.scope, s.serial, success) == Result::invalid);
}

// Exercise every real ProjectPlan range, including the final short chunk.
void turn(Queue& q, Id id, uint32_t n, uint32_t match, Ceiling limit = Ceiling::normal) {
    CHECK(id != 0);
    const uint32_t width = n == 8192 ? 2048 : 2044;
    const uint32_t pieces = n == 8192 ? 4 : 16;
    for (uint32_t i = match / width; i < pieces; ++i) {
        auto s = issue(q, id, Kind::prefill, limit);
        CHECK(s.reused == match && s.begin == i * width);
        CHECK(s.end == (i + 1) * width - (i + 1 == pieces));
        finish(q, s, Result::advanced);
    }
    auto d = issue(q, id, Kind::decode, limit);
    CHECK(d.reused == match && d.begin == 0 && d.end == 64);
    finish(q, d, Result::committed);
    CHECK(!q.bytes().background && !q.bytes().chat);
}

void capacities() {
    for (auto n : {8192U, 32704U}) {
        for (auto limit : {Ceiling::normal, Ceiling::provisioned}) {
            for (bool shared : {false, true}) {
                for (auto slots : {1U, 2U, 4U, 8U}) {
                    Queue q({a}, limit);
                    const auto& ids = shared ? (n == 8192 ? shortPublic : longPublic) : IDs{};
                    const uint64_t prefix = shared ? (n == 8192 ? 6144 : 30720) * row : 0;
                    const uint64_t tail = (shared ? 2560 : n == 8192 ? 8704 : 32768) * row;
                    const unsigned fit = shared ? 8 : n == 8192 ?
                        (limit == Ceiling::normal ? 6 : 8) : (limit == Ceiling::normal ? 1 : 2);
                    std::deque<Id> line;
                    for (unsigned i = 0; i < slots; ++i) {
                        line.push_back(q.agent(a, i, n, ids));
                        CHECK(line.back());
                    }
                    for (unsigned i = 0; i < slots; ++i) {
                        if (i == fit) {
                            const auto held = prefix + i * tail;
                            CHECK(!q.next() && q.blocked() && q.blocked()->ticket == line[i]);
                            CHECK(q.blocked()->required == held + tail + Queue::reserve);
                            CHECK(q.bytes().charged() == held);
                            auto chat = issue(q, q.chat(a, 2048, 256), Kind::chat, limit);
                            CHECK(q.bytes().charged() == held + Queue::reserve);
                            finish(q, chat, Result::delivered);
                            CHECK(q.bytes().charged() == held);
                            CHECK(q.release(a, line[0]));
                            turn(q, line[i], n, 0, limit);
                            CHECK(q.bytes().charged() == held);
                            break;
                        }
                        turn(q, line[i], n, i ? uint32_t(ids.size()) : 0, limit);
                        CHECK(q.bytes().prefix == prefix && q.bytes().tails == (i + 1) * tail);
                    }
                    if (fit >= slots && (shared || limit == Ceiling::provisioned) &&
                        prefix + (slots + 1) * tail + Queue::reserve <= uint64_t(limit)) {
                        turn(q, q.agent(a, 0, n, ids), n, uint32_t(ids.size()), limit);
                        CHECK(!q.release(a, line.front()));
                        CHECK(q.bytes().charged() == prefix + slots * tail);
                    }
                }
            }
        }
    }
}

void isolation() {
    for (const auto& grants : {std::vector<Scope>{a, a}, std::vector<Scope>{Scope{}}}) {
        bool rejected = false;
        try { Queue invalid(grants); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
    Queue q({a, b});
    for (const auto& bad : {other, model, expired, Scope{}}) {
        CHECK(!q.agent(bad, 0, 8192, shortPublic) && !q.chat(bad) && !q.revoke(bad));
    }
    CHECK(!q.agent(a, 8, 8192) && !q.agent(a, 1, 8224));
    CHECK(!q.agent(a, 0, 8192, IDs(6145, 3)) && !q.agent(a, 0, 8192, IDs(8192, 3)));
    CHECK(!q.agent(a, 0, 8192, IDs(2048, 151936)));
    CHECK(!q.chat(a, 2049) && !q.chat(a, 0) && !q.chat(a, 41, 257) && !q.chat(a, 41, 0));
    const auto original = q.agent(a, 0, 8192, shortPublic);
    CHECK(!q.agent(a, 0, 8192) && !q.cancel(b, original));
    turn(q, original, 8192, 0);
    CHECK(!q.release(b, original));
    turn(q, q.agent(b, 0, 8192, shortPublic), 8192, 0);
    CHECK(q.bytes().prefix == 2 * 6144 * row);
    IDs edited = shortPublic;
    ++edited[2048];
    const auto partial = q.agent(a, 1, 8192, edited);
    turn(q, partial, 8192, 2048);
    CHECK(q.bytes().tails == (2 * 2560 + 6656) * row);
    // Width mismatch and an explicit private request both keep the old
    // mapping charged without using any of its rows.
    const auto mismatch = q.agent(a, 2, 32704, longPublic);
    CHECK(!q.next() && q.blocked() && q.blocked()->required == (24064 + 32768 + 2560) * row);
    CHECK(q.release(a, partial));
    turn(q, mismatch, 32704, 0);
    CHECK(q.bytes().prefix == 2 * 6144 * row && q.release(a, mismatch));
    turn(q, q.agent(a, 2, 8192), 8192, 0);
    CHECK(q.revoke(b) && !q.chat(b) && q.bytes().prefix == 6144 * row);
    CHECK(q.revoke(a) && !q.bytes().charged());
}

void cancellation() {
    Queue q({a, b});
    const auto old = q.agent(a, 0, 8192, shortPublic);
    turn(q, old, 8192, 0);
    const auto held = q.bytes().charged();
    auto waiting = q.agent(a, 3, 8192);
    CHECK(q.cancel(a, waiting) && !q.cancel(a, waiting));
    auto dropped = q.chat(a);
    CHECK(!q.cancel(b, dropped) && q.cancel(a, dropped) && !q.next());
    const auto replacing = q.agent(a, 0, 8192, shortPublic);
    auto chunk = issue(q, replacing, Kind::prefill);
    CHECK(q.bytes().charged() == held + 2560 * row && !q.release(a, old));
    finish(q, chunk, Result::advanced);
    auto foreground = issue(q, q.chat(a), Kind::chat);
    CHECK(q.bytes().charged() == held + (2560 + 512) * row);
    CHECK(q.cancel(a, foreground.ticket) && !q.cancel(a, foreground.ticket));
    CHECK(q.bytes().chat == 512 * row);
    finish(q, foreground, Result::discarded);
    // Even a cancelled chat consumes this boundary.
    auto retry = q.chat(a);
    auto decode = issue(q, replacing, Kind::decode);
    CHECK(q.cancel(a, replacing) && q.bytes().background == 2560 * row);
    finish(q, decode, Result::discarded);
    CHECK(q.bytes().charged() == held && q.release(a, old));
    finish(q, issue(q, retry, Kind::chat), Result::delivered);
    CHECK(q.bytes().charged() == 6144 * row);
    CHECK(q.revoke(a));

    auto retained = q.agent(b, 0, 32704);
    turn(q, retained, 32704, 0);
    auto blocked = q.agent(b, 0, 32704); // replacement cannot borrow its live predecessor
    CHECK(!q.next() && q.blocked() && q.blocked()->ticket == blocked);
    CHECK(q.cancel(b, blocked) && !q.blocked() && q.bytes().tails == 32768 * row);
    CHECK(q.release(b, retained));
    auto pending = q.agent(b, 1, 32704, longPublic);
    chunk = issue(q, pending, Kind::prefill);
    CHECK(q.cancel(b, pending) && q.bytes().background == 33280 * row);
    finish(q, chunk, Result::discarded);
    CHECK(!q.bytes().charged());
    for (int path = 0; path < 3; ++path) {
        pending = q.agent(b, 1, 32704, longPublic);
        finish(q, issue(q, pending, Kind::prefill), Result::advanced);
        foreground = issue(q, q.chat(b), Kind::chat);
        if (path == 0) CHECK(q.cancel(b, pending));
        if (path == 2) {
            CHECK(q.chat(b) && q.agent(b, 2, 8192));
            CHECK(q.revoke(b) && !q.chat(b));
        }
        CHECK(q.bytes().charged() == (33280 + 512) * row);
        finish(q, foreground, path == 0 ? Result::delivered : Result::discarded, path != 1);
        CHECK(!q.bytes().charged() && !q.next());
    }
}

void fairness() {
    for (uint32_t n : {8192U, 32704U}) {
        Queue q({a});
        const auto& ids = n == 8192 ? shortPublic : longPublic;
        std::deque<Id> bg, fg;
        for (unsigned i = 0; i < 8; ++i) bg.push_back(q.agent(a, i, n, ids));
        for (unsigned i = 0; i < 16; ++i) fg.push_back(q.chat(a));
        CHECK(!q.chat(a));
        unsigned actions = 0;
        for (unsigned turnIndex = 0; turnIndex < 16; ++turnIndex) {
            const unsigned chunks = turnIndex ? 1 : n == 8192 ? 4 : 16;
            for (unsigned i = 0; i <= chunks; ++i) {
                finish(q, issue(q, fg.front(), Kind::chat), Result::delivered);
                fg.pop_front();
                fg.push_back(q.chat(a)); // never let chat run dry
                auto s = issue(q, bg.front(), i == chunks ? Kind::decode : Kind::prefill);
                finish(q, s, i == chunks ? Result::committed : Result::advanced);
                ++actions;
            }
            bg.pop_front();
            bg.push_back(q.agent(a, turnIndex % 8, n, ids));
            CHECK(bg.back());
        }
        CHECK(actions == (n == 8192 ? 35U : 47U));
    }

    Queue q({a, b});
    auto first = q.agent(a, 0, 8192, shortPublic);
    finish(q, issue(q, first, Kind::prefill), Result::advanced);
    auto foreign = q.chat(b);
    finish(q, issue(q, q.chat(a), Kind::chat), Result::delivered);
    auto local = q.chat(a);
    for (int i = 1; i < 4; ++i) finish(q, issue(q, first, Kind::prefill), Result::advanced);
    finish(q, issue(q, first, Kind::decode), Result::committed);
    finish(q, issue(q, foreign, Kind::chat), Result::delivered);
    finish(q, issue(q, local, Kind::chat), Result::delivered);
}

void bypass() {
    Queue q({a, b});
    auto first = q.agent(a, 0, 32704);
    turn(q, first, 32704, 0);
    const auto head = q.agent(b, 0, 32704);
    const auto small = q.agent(a, 1, 8192), next = q.agent(a, 2, 8192);
    CHECK(q.blocked() && q.blocked()->ticket == head && !q.blocked()->bypassed);
    if (trace) std::cout << "waiting ticket " << head << " held " << q.bytes().charged()
                         << " required " << q.blocked()->required << '\n';
    turn(q, small, 8192, 0);
    CHECK(!q.next() && q.blocked()->bypassed);
    if (trace) std::cout << "bypassed once by " << small << " held " << q.bytes().charged()
                         << " required " << q.blocked()->required << '\n';
    auto c = issue(q, q.chat(a, 2048, 256), Kind::chat);
    if (trace) std::cout << "chat ticket " << c.ticket << " charged " << q.bytes().charged() << '\n';
    finish(q, c, Result::delivered);
    CHECK(!q.next() && q.release(a, first) && !q.blocked());
    turn(q, head, 32704, 0);
    turn(q, next, 8192, 0);
    if (trace) std::cout << "released " << first << " then committed " << head << " and " << next
                         << " held " << q.bytes().charged() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    trace = argc == 2 && std::string(argv[1]) == "--trace";
    if (argc != 1 && !trace) return 64;
    capacities();
    isolation();
    cancellation();
    fairness();
    bypass();
    std::cout << "PASS 32 capacity schedules, scoped release, cancellation, revocation and fairness\n";
}
