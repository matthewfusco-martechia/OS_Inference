#pragma once

#include "OscillaProjectBudget.h"
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <vector>

// CPU research policy. The host serializes calls, resolves verified grants
// before every action and owns all prompts, token buffers and actual releases.
namespace project_trial {
using Id = uint64_t;
using Scope = std::array<Id, 4>; // opaque owner, project, model/execution, grant epoch
enum class Ceiling : uint64_t { normal = 2560ULL << 20, provisioned = 4ULL << 30 };
enum class Kind { prefill, decode, chat };
enum class Result { invalid, advanced, committed, delivered, discarded };

struct Step {
    Scope scope;
    Id ticket, serial;
    Kind kind;
    // Half-open prompt range for prefill. The atomic decode and private chat
    // steps report the output allowance. Reuse excludes newly created rows.
    uint32_t begin, end, reused;
};
struct Accounting {
    uint64_t prefix = 0, tails = 0, background = 0, chat = 0;
    uint64_t charged() const { return prefix + tails + background + chat; }
};
struct Wait {
    Id ticket;
    uint64_t required;
    bool bypassed;
};

class Queue {
public:
    static constexpr uint64_t reserve = 2560ULL * 46080;
    explicit Queue(const std::vector<Scope>& grants, Ceiling limit = Ceiling::normal,
                   uint32_t pageBytes = 16384);
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    // A zero ticket means rejection without enqueueing. Pass only complete,
    // verified PUBLIC chunks here, never an agent's private suffix.
    Id agent(const Scope&, unsigned slot, uint32_t tokens,
             const std::vector<uint32_t>& publicIDs = {});
    Id chat(const Scope&, uint32_t tokens = 41, uint32_t limit = 64);
    bool cancel(const Scope&, Id ticket);
    bool release(const Scope&, Id committedTicket);
    bool revoke(const Scope&);

    // At most one outstanding command. Even after cancellation, drain only
    // after all writes and temporary allocations have been accounted for.
    std::optional<Step> next();
    Result drain(const Scope&, Id serial, bool success = true);
    Accounting bytes() const;
    std::optional<Wait> blocked() const;

private:
    struct Branch { Id ticket = 0; uint64_t bytes = 0; };
    struct Domain {
        bool enabled = true;
        uint64_t bytes = 0;
        uint32_t width = 0;
        std::vector<uint32_t> ids;
        std::array<Branch, 8> branches{};
    };
    struct Request {
        Scope scope;
        Id id;
        uint32_t tokens, output, width;
        unsigned slot;
        std::vector<uint32_t> ids;
        bool bypassed = false;
    };
    struct Reservation {
        Request request;
        OscProjectBudget budget;
        uint32_t reused, completed;
        bool cancelled = false;
    };
    bool enabled(const Scope&) const;
    bool plan(const Request&, OscProjectBudget&, uint32_t& reused) const;
    void admit();
    const uint64_t ceiling;
    const uint32_t page;
    std::map<Scope, Domain> domains;
    std::deque<Request> agents, chats;
    std::optional<Reservation> background, foreground;
    std::optional<Step> running;
    Id ticket = 0, serial = 0;
    bool lastChat = false;
};
} // namespace project_trial
