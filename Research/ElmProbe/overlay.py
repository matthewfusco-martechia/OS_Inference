"""Render only disabled source fragments against published landmarks, never a build."""
from pathlib import Path
from hashlib import sha256

READER = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
METAL = "Sources/OscillaEngine/Metal/MetalBackend.mm"
PINS = {READER: "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
        METAL: "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16"}


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("ambiguous landmark")
    return source.replace(old, new)


def render():
    source = {}
    for path, pin in PINS.items():
        raw = (Path("Review")/path).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("source drift")
        source[path] = raw.decode()
    # Hold the exact input to argMax. A later slice of output.logits could be re-evaluated.
    reader = once(source[READER], "        let prediction = argMax(output.logits[0, -1], axis: -1)",
                  """        let elmRow = output.logits[0, -1]
        let prediction = argMax(elmRow, axis: -1)""")
    first = "        let first = prediction.item(UInt32.self)"
    reader = once(reader, first, first + """
        let elmCapture: ((MLXArray, UInt32) throws -> Void)? = nil
        try elmCapture?(elmRow, first)""")
    # Nothing allocates or enables the host-owned page. Copy after the actual greedy dispatch.
    end = "        [enc endEncoding];\n        commands[s] = cb;"
    metal = once(source[METAL], end, """        [enc endEncoding];
        Buffer elmPage = nil;
        if (elmPage && step == 0) {
            require(c.vocab == 151936 && position == 32704 && s == 0 &&
                    p->next == 1 && p->forced == -1 && elmPage.length == 311296,
                    "Elm capture scope");
            auto copy = [cb blitCommandEncoder];
            require(copy != nil, "Elm capture encoder");
            const NSUInteger n = 2*c.vocab;
            [copy copyFromBuffer:logits sourceOffset:0 toBuffer:elmPage destinationOffset:0 size:n];
            [copy copyFromBuffer:parameters sourceOffset:0 toBuffer:elmPage destinationOffset:n size:16];
            [copy copyFromBuffer:results sourceOffset:0 toBuffer:elmPage destinationOffset:n+16 size:4];
            [copy copyFromBuffer:tokens sourceOffset:0 toBuffer:elmPage destinationOffset:n+20 size:4];
            [copy copyFromBuffer:tokens sourceOffset:4 toBuffer:elmPage destinationOffset:n+24 size:4];
            [copy endEncoding];
        }
        commands[s] = cb;""")
    return {READER: reader.encode(), METAL: metal.encode()}


if __name__ == "__main__":
    for path, content in render().items():
        print(sha256(content).hexdigest(), path)
