// Test-only authority. Distinct synthetic requests, independent evidence
    // of explicit local cancellation, and a separate chat retention grant.
    std::array<uint32_t,N> later{};
    std::array<uint32_t,160> privateInput{};
    const uint32_t *input(unsigned i) const {
        return i==0?prompt.data():i==1?later.data():privateInput.data();
    }
    struct Receipt {
        uint64_t serial,request,prompt,backing,flight,owner,route;
    };
    std::array<Receipt,3> authorized{};
    OscLiveBinding receipt{};
    bool localCancel=false, retained=true, useDefault=false;
    unsigned confirms=0;
#if OS_PROJECT_CREATOR_ROLLBACK
    RetainedChatReceipt committed{};
    uint64_t sampleOverride=0;
    void recordLocalCancel() {
        if (!localCancel || !receipt.id || !authorized[2].serial) return;
        const auto& a=authorized[0];
        const auto& c=authorized[2];
        committed={s.current.reader,s.current.generation,s.current.scope,s.current.lease,s.ledger,
                   a.owner,a.request,a.serial,a.backing,c.owner,c.request,c.serial,c.prompt,
                   receipt.id,receipt.active,0};
    }
    RetainedChatReceipt retainedAfterCancellation() noexcept override {
        ++confirms;
        if (useDefault) return OscPrefixBridge::retainedAfterCancellation();
        // No reentrant shortcut to collecting, clearing or paying.
        CHECK(!gate()->settle());
        OscBridgeReport report{};
        CHECK(!osc_prefix_bridge_progress(this,gate(),&held,nullptr,&report));
        if (!localCancel || !retained || inactive || childCancelled) return {};
        auto r=committed;
        r.observedNs=sampleOverride?sampleOverride:now;
        return r;
    }
#endif
