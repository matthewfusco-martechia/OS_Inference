#pragma once
// Included only by the disposable Objective-C++ capture build. No weights,
// token IDs or inactive KV rows are accepted by the writer.
#include <CommonCrypto/CommonDigest.h>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

namespace oscilla {
namespace {
class ProjectVectors {
    using B = id<MTLBuffer>;
    struct File {
        dev_t device;
        ino_t inode;
        size_t size;
        std::string hash;
    };
    struct Handle {
        int value;
        ~Handle() { if (value >= 0) close(value); }
    };
    Handle directory{-1};
    unsigned prompt = 0, prefix = 0, pitch = 0, tail = 0, frames = 0;
    std::map<std::string, File> files;

    bool matches(const std::string& name, const File& f, bool complete) const {
        struct stat s{};
        return fstatat(directory.value, name.c_str(), &s, AT_SYMLINK_NOFOLLOW) == 0 &&
            S_ISREG(s.st_mode) && s.st_uid == geteuid() && s.st_dev == f.device &&
            s.st_ino == f.inode && s.st_nlink == 1 && (!complete ||
            ((s.st_mode & 07777) == 0600 && s.st_size == off_t(f.size)));
    }
    void inspect() const {
        struct stat s{};
        require(directory.value >= 0 && !fstat(directory.value, &s) && S_ISDIR(s.st_mode) &&
                s.st_uid == geteuid() && (s.st_mode & 07777) == 0700,
                "Expected private vector directory");
        Handle duplicate{openat(directory.value, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
        DIR *stream = fdopendir(duplicate.value);
        require(stream, "Cannot inspect vector directory");
        duplicate.value = -1;
        size_t entries = 0;
        errno = 0;
        while (const auto *entry = readdir(stream)) {
            if (strcmp(entry->d_name, ".") && strcmp(entry->d_name, "..")) ++entries;
        }
        const int err = errno;
        require(!closedir(stream) && !err && entries == files.size(), "Unexpected vector files");
        for (const auto& item : files)
            require(matches(item.first, item.second, true), "Changed vector output");
    }

    // Hash directly from the active ranges. On requests 1..3 recheck the
    // public planes against the first snapshot without writing them again.
    template<class Body>
    void writeFile(const std::string& name, size_t bytes, bool compare, Body body) {
        Handle fd{-1};
        if (!compare) {
            fd.value = openat(directory.value, name.c_str(),
                              O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            struct stat s{};
            require(fd.value >= 0 && !fstat(fd.value, &s) && S_ISREG(s.st_mode) &&
                    s.st_uid == geteuid() && s.st_nlink == 1, "Cannot create vector file");
            require(files.emplace(name, File{s.st_dev, s.st_ino, bytes, {}}).second &&
                    !fchmod(fd.value, 0600), "Invalid vector file");
        }
        size_t total = 0;
        CC_SHA256_CTX hash{};
        require(CC_SHA256_Init(&hash) == 1, "Cannot initialize digest");
        body([&](const void *data, size_t n) {
            require(data && n && n <= bytes - total && n <= UINT32_MAX &&
                    CC_SHA256_Update(&hash, data, CC_LONG(n)) == 1, "Invalid active range");
            total += n;
            if (compare) return;
            auto at = static_cast<const unsigned char *>(data);
            while (n) {
                const auto written = write(fd.value, at, n);
                if (written < 0 && errno == EINTR) continue;
                require(written > 0, "Failed to save vector data");
                at += written;
                n -= size_t(written);
            }
        });
        unsigned char result[CC_SHA256_DIGEST_LENGTH];
        require(total == bytes && CC_SHA256_Final(result, &hash) == 1, "Incomplete vector");
        std::string hex;
        for (auto byte : result) {
            constexpr auto digits = "0123456789abcdef";
            hex += digits[byte >> 4];
            hex += digits[byte & 15];
        }
        auto& f = files.at(name);
        if (compare) {
            require(f.hash == hex, "Public KV differs across requests");
        } else {
            f.hash = hex;
            int out = fd.value;
            fd.value = -1;
            require(!close(out) && matches(name, f, true), "Incomplete private write");
        }
    }
    void planes(const std::string& name, const std::vector<B>& kv, unsigned capacity,
                unsigned active, bool compare) {
        require(kv.size() == 240 && active <= capacity, "Unexpected KV geometry");
        writeFile(name, 1152ULL * active, compare, [&](auto append) {
            for (unsigned i = 0; i < 6; ++i) {
                B plane = kv[6 * 20 + i];
                const size_t stride = i % 3 ? 4 : 64;
                require(plane.length == 8 * capacity * stride && plane.contents,
                        "Unexpected head pitch");
                const auto data = static_cast<const unsigned char *>(plane.contents);
                for (unsigned head = 0; head < 8; ++head)
                    append(data + head * capacity * stride, active * stride);
            }
        });
    }
public:
    static constexpr unsigned vectorBytes = 40 * 128 * 2;

    void start(const char *path, uint32_t n) {
        require(path && path[0] == '/' && path[strlen(path) - 1] != '/' && !prompt &&
                (n == 8192 || n == 32704), "Expected one private capture");
        directory.value = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        inspect();
        prompt = n;
        prefix = n == 8192 ? 6144 : 30660;
        pitch = n == 8192 ? 6144 : 30720;
        tail = n + 1 - prefix;
    }

    void validate(uint32_t position, uint32_t rows, uint32_t shared, uint32_t publicPitch,
                  uint32_t capacity, uint32_t privatePosition) const {
        require(prompt && frames < 4 && position == prompt && rows == prompt + 1 &&
                shared == prefix && publicPitch == pitch && capacity == 2560 &&
                privatePosition + 1 == tail, "Unexpected native decode position");
    }

    void capture(B sample, const std::vector<B>& shared, const std::vector<B>& suffix) {
        require(frames < 4 && sample.length == 2 * vectorBytes && sample.contents,
                "Missing query or attended result");
        const auto data = static_cast<const unsigned char *>(sample.contents);
        const auto index = std::to_string(frames) + ".bin";
        planes("public.bin", shared, pitch, prefix, frames != 0);
        planes("tail" + index, suffix, 2560, tail, false);
        writeFile("q" + index, vectorBytes, false, [&](auto append) { append(data, vectorBytes); });
        writeFile("out" + index, vectorBytes, false, [&](auto append) {
            append(data + vectorBytes, vectorBytes);
        });
        ++frames;
    }

    void complete() {
        require(frames == 4 && files.size() == 13, "Incomplete vector group");
        inspect();
        std::string json =
            "{\"blocks\":256,\"cases\":[\"baseline\",\"agent_a\",\"agent_b\",\"chat\"],"
            "\"layer\":20,\"manifest\":\"87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7\","
            "\"prompt\":" + std::to_string(prompt) + ",\"public_rows\":" + std::to_string(prefix) +
            ",\"schema\":1,\"sha256\":{";
        for (const auto& entry : files) {
            if (json.back() != '{') json += ',';
            json += "\"" + entry.first + "\":\"" + entry.second.hash + "\"";
        }
        json += "},\"source\":\"625f87118665f65e4315b0594b01ecfc8264515f\",\"step\":0,\"tail_rows\":"
              + std::to_string(tail) + "}";
        writeFile("capture.json", json.size(), false, [&](auto append) {
            append(json.data(), json.size());
        });
        inspect();
    }

    void abort() noexcept {
        for (const auto& item : files) {
            if (matches(item.first, item.second, false))
                unlinkat(directory.value, item.first.c_str(), 0);
        }
    }
};

ProjectVectors layer20;
} // namespace
} // namespace oscilla

extern "C" bool os_vectors_begin(const char *path, uint32_t n) {
    try { oscilla::layer20.start(path, n); return true; }
    catch (...) { return false; }
}
extern "C" bool os_vectors_finish() {
    try { oscilla::layer20.complete(); return true; }
    catch (...) { return false; }
}
extern "C" void os_vectors_abort() { oscilla::layer20.abort(); }
