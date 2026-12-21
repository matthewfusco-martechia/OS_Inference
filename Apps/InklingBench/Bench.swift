import Foundation
import MLX
import MLXLLM
import MLXLMCommon

// All tokenization and chat templating happens before measurement in prepare.py.
struct InputLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer { PreEncoded() }
}
struct PreEncoded: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { preconditionFailure("Supply preencoded inputs") }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { preconditionFailure("Decode after timing") }
    func convertTokenToId(_ token: String) -> Int? { token == eosToken ? 200006 : nil }
    func convertIdToToken(_ id: Int) -> String? { id == 200006 ? eosToken : nil }
    var bosToken: String? { nil }
    var eosToken: String? { "<|content_model_end_sampling|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?) throws -> [Int] {
        throw TokenizerError.missingChatTemplate
    }
}
struct TaskInput: Decodable {
    var name: String
    var ids: [Int]
    var limit: Int
}
struct Row: Encodable {
    let name, mode: String
    let tokens: [Int]
    let seconds, first: Double
    let visible: Double?
    let peak: Int
    let nativeBlocks: UInt64
}
enum Failure: Error { case model, input, execution }
private final class Request {
    let model: any LanguageModel
    let cache: [any KVCache]
    let start: Double
    var ids=[Int]()
    var first=0.0
    var visible: Double?
    var text=false
    init(_ model: any LanguageModel, _ cache: [any KVCache], _ start: Double) {
        self.model=model
        self.cache=cache
        self.start=start
    }
    func record(_ n:Int) {
        let t=ProcessInfo.processInfo.systemUptime-start
        if ids.isEmpty { first=t }
        if text && n<200000 && visible==nil {visible=t}
        if n==200004 {text=true}
        ids.append(n)
    }
}
import Cmlx

@main struct Bench {
    static func main() async throws {
        let args=CommandLine.arguments
        guard args.count==3 else { throw Failure.input }
        let dir=URL(fileURLWithPath:args[1])
        let inputs=try JSONDecoder().decode([TaskInput].self,from:Data(contentsOf:URL(fileURLWithPath:args[2])))
        let ctx=try await LLMModelFactory.shared.load(from:dir,using:InputLoader())
        let model=ctx.model
        let native=ProcessInfo.processInfo.environment["OSC_INKLING_NATIVE"]=="1"
        guard String(describing:type(of:model))=="Inkling2LoopModel",
              ((model as? any DSparkSpeculativeModel)?.dsparkBlockSize ?? 0) == 0 else { throw Failure.model }
        for input in inputs {
            guard input.ids.count>1, input.ids.allSatisfy({(0..<200058).contains($0)}),
                  (1...4096).contains(input.limit), input.ids.count+input.limit<=8192 else {throw Failure.input}
            let params=GenerateParameters(maxTokens:input.limit,temperature:0)
            let x=LMInput(tokens:MLXArray(input.ids.map{Int32($0)}),tokenIds:input.ids)
            Stream.defaultStream(.gpu).synchronize()
            Memory.peakMemory=0
            let before=osc_inkling_calls()
            let start=ProcessInfo.processInfo.systemUptime
            let cache=model.newCache(parameters:params).map { c -> any KVCache in
                if let conv=c as? NonQuantizableKVCacheSimple {
                    let plain=KVCacheSimple()
                    plain.step=conv.step
                    return plain
                }
                return c
            }
            let request=Request(model,cache,start)
            if native {
                guard case .logits(let out)=try model.prepare(x,cache:cache,windowSize:512) else {throw Failure.execution}
                let stream=StreamOrDevice.default
                let ok=withExtendedLifetime((out,request,stream)) {
                    osc_inkling_run(out.logits.ctx,UInt32(input.limit),{ ptr, token, output in
                        let r=Unmanaged<Request>.fromOpaque(ptr!).takeUnretainedValue()
                        var copy=mlx_array_new()
                        guard mlx_array_set(&copy,token)==0 else {return false}
                        let y=r.model(MLXArray(copy),cache:r.cache)
                        return withExtendedLifetime(y) {mlx_array_set(output,y.ctx)==0}
                    },{ ptr, token in
                        Unmanaged<Request>.fromOpaque(ptr!).takeUnretainedValue().record(Int(token))
                        return true
                    },Unmanaged.passUnretained(request).toOpaque(),stream.ctx)
                }
                guard ok else {throw Failure.execution}
            } else {
                var it=try TokenIterator(input:x,model:model,cache:cache,parameters:params,stopTokenIDs:[200006])
                while let n=it.next() {
                    request.record(n)
                    if n==200006 || request.ids.count>=input.limit {break}
                }
                if let failure=it.generationFailure {throw failure}
            }
            Stream.defaultStream(.gpu).synchronize()
            let elapsed=ProcessInfo.processInfo.systemUptime-start
            let calls=osc_inkling_calls()-before
            let steps=min(input.limit-1,request.ids.count)
            guard !request.ids.isEmpty, calls == (native ? UInt64(48*steps) : 0) else {throw Failure.execution}
            let row=Row(name:input.name,mode:native ? "oscilla-hybrid":"mlx",tokens:request.ids,
                seconds:elapsed,first:request.first,visible:request.visible,peak:Memory.peakMemory,nativeBlocks:calls)
            FileHandle.standardOutput.write(try JSONEncoder().encode(row)+Data([10]))
        }
    }
}
