// Compiled beside the unchanged retained-chat host. Fresh controls always
// start with a new process, model, credential and empty serial reader.
private extension DistinctTrial {
    func isolated() throws -> CombinedRecord {
        guard grant.fresh else { throw ProjectAccessError.mismatched }
        try ordinary(2)
        try snapshot("final")
        try grant.requireActive(owner: scope)
        guard grant.approvals == 0, grant.replacements == 0, events.count == 1,
              mapping == 0, privateBytes == UInt64(512 * rowBytes)
        else { throw EngineError("distinct_state") }
        return [
            "schema": 1, "mode": "distinct-chat", "profile": profile, "n": 8192,
            "owner_denied": true, "clock_ns": clock, "end_ns": end, "audited_ns": now(),
            "turns": events, "audits": audits, "held": held,
        ]
    }
}

func distinctProbe(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    guard args.count == 5, args[2] == "8192", args[3] == "distinct-chat",
          ["fresh-t0","fresh-t1","layer","decode","cancel-chat","cancel-agent"].contains(args[4]),
          env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
          env["OS_PROJECT_COMBINED_ACK"] == "1", env["OS_RESEARCH_ARCHIVE"] == nil,
          env["OS_PROBE_TIMING_ONLY"] == nil, env["HF_HUB_OFFLINE"] == "1",
          env["TRANSFORMERS_OFFLINE"] == "1", let model = env["OSCILLA_MODEL_DIR"] else {
        throw EngineError("Expected the registered distinct 8K experiment")
    }
    let root = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: model)
    let standard = try Fixture.load(root, manifest: manifest, size: 8192)
    guard standard.count == 3, naturalReplies.count == 3,
          zip(standard, naturalReplies).allSatisfy({ $0.0.pin == $0.1.prompt }),
          privateTests.count == 2 else { throw EngineError("distinct_input") }
    for test in privateTests { try test.verify() }
    let a = privateTests[0], b = privateTests[1]
    guard a.fixture.pin != b.fixture.pin, Set(a.digits).isDisjoint(with: Set(b.digits)),
          a.fixture.prompt.prefix(3) == b.fixture.prompt.prefix(3),
          a.fixture.prompt.dropFirst(9) == b.fixture.prompt.dropFirst(9)
    else { throw EngineError("distinct_input") }

    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    guard hex(fingerprint) == modelPin else { throw EngineError("Unexpected checkpoint") }
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let grant = try DistinctGrant(lease, standard, args[4])
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: grant)
    for test in privateTests {
        try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: test.fixture)
    }
    let trial = DistinctTrial(args[4], foreign.scope, reader, grant)
    let event = try grant.fresh ? trial.isolated() : trial.execute()
    try emit(event)
    try withExtendedLifetime(trial) { try acknowledge() }
}
