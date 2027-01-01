"""Read-only classification of non-executable Clang modules for one pinned Apple SDK.

The compiler cache is never a source of launchable files. Check owner, permissions,
location, identity and compiler provenance separately. This is not a general Mach-O
parser, a linker or a proof of module content safety.
"""
import struct


def need(ok, message):
    if not ok:
        raise ValueError(message)


def clang_module(data):
    """Recognize only this arm64 MH_OBJECT layout, which contains no code."""
    need(isinstance(data, bytes) and len(data) >= 1112, "short module")
    header = struct.unpack_from("<8I", data)
    need(header == (0xfeedfacf, 0x0100000c, 0, 1, 4, 1080, 0x2000, 0), "header")
    # Exactly one unnamed segment and eleven contiguous sections.
    cmd, length, name, vm, span, fileoff, size, mx, init, count, flags = struct.unpack_from(
        "<II16sQQQQ4I", data, 32)
    need((cmd, length, name, vm, fileoff, mx, init, count, flags) ==
         (25, 952, bytes(16), 0, 1112, 7, 7, 11, 0) and
         span == size and fileoff + size < len(data), "segment")
    expected = (
        (b"__text", b"__TEXT", 0, 0x80000000),
        (b"__clangast", b"__CLANG", 3, 0),
        (b"__objc_imageinfo", b"__DATA", 0, 0x10000000),
        *((k, b"__DWARF", 0, 0x02000000) for k in (
            b"__debug_abbrev", b"__debug_info", b"__debug_str", b"__apple_names",
            b"__apple_objc", b"__apple_namespac", b"__apple_types", b"__debug_line")),
    )
    pos = fileoff
    ast = 0
    for n, (field, group, align, attrs) in enumerate(expected):
        section = struct.unpack_from("<16s16sQQ8I", data, 104 + 80 * n)
        key, seg, addr, amount, start = section[:5]
        need(key == field.ljust(16, b"\0") and seg == group.ljust(16, b"\0") and
             section[5:] == (align, 0, 0, attrs, 0, 0, 0), "section")
        need(addr == pos - fileoff and start == pos and
             pos + amount <= fileoff + size and
             (amount == 0 if n == 0 else amount > 0), "extent or code")
        if n == 1:
            need(amount >= 4 and data[pos:pos+4] == b"CPCH", "Clang AST")
            ast = amount
        if n == 2:
            need(amount == 8 and data[pos:pos+8] == b"\0\0\0\0@\0\0\0", "image info")
        pos += amount
    need(pos == fileoff + size, "unaccounted bytes")
    need(struct.unpack_from("<6I", data, 984) == (50, 24, 1, 0xE0000, 0, 0), "build")
    sym = (pos + 7) & ~7
    need(struct.unpack_from("<6I", data, 1008) == (2, 24, sym, 4, sym + 64, 32)
         and sym + 96 == len(data) and not any(data[pos:sym]), "symbol extent")
    need(struct.unpack_from("<20I", data, 1032) ==
         (11, 80, 0, 4, 4, 0, 4) + (0,) * 13, "dynamic symbols")
    names = b"\0___clang_ast\0ltmp2\0ltmp1\0ltmp0\0"
    need(data[sym+64:] == names, "symbol names")
    symbols = tuple(struct.iter_unpack("<IBBHQ", data[sym:sym+64]))
    need(symbols == ((26, 14, 1, 0, 0), (20, 14, 2, 0, 0),
                     (1, 14, 2, 0, 0), (14, 14, 3, 0, ast)), "symbol layout")
    return {"kind": "arm64-clang-ast", "text_bytes": 0, "ast_bytes": ast}


def classify(name, data):
    """No execution or file access. Unknown SDK artifacts require separate review."""
    need(isinstance(data, bytes) and isinstance(name, str) and
         name and "/" not in name and "\\" not in name, "name or data")
    if name.endswith(".pcm"):
        return clang_module(data)
    if name == "modules.timestamp":
        need(not data, "timestamp")
        return {"kind": "timestamp"}
    if name == "modules.idx":
        need(data.startswith(b"BCGI\x01\x08\x00\x00") and len(data) > 8, "index")
        return {"kind": "clang-index"}
    need(name.endswith(".swiftmodule") and data.startswith(b"---\npath:") and
         b"\0" not in data, "unsupported cache entry")
    return {"kind": "swift-interface-record"}
