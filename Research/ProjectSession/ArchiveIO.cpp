// Opt-in research archive. The platform supplies authenticated ciphertext.
// All I/O is relative to a private directory. Never truncate the current entry.
#include "ArchiveIO.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <cstdint>
#include <string>

namespace {
constexpr char pending[] = ".oscilla-prefix-v1.pending";
}

struct OSProjectFile {
    int dir = -1, lock = -1, file = -1;
    std::string name;
    bool writing = false, flushed = false;
    size_t size = 0, position = 0;
    bool ownsPending(struct stat& live, struct stat& named) const {
        return writing && !fstat(file, &live) &&
               !fstatat(dir, pending, &named, AT_SYMLINK_NOFOLLOW) &&
               live.st_dev == named.st_dev && live.st_ino == named.st_ino;
    }
    ~OSProjectFile() {
        struct stat live{}, named{};
        if (ownsPending(live, named)) unlinkat(dir, pending, 0);
        if (file >= 0) close(file);
        if (lock >= 0) close(lock);
        if (dir >= 0) close(dir);
    }
};

namespace {
constexpr int safe = O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
bool privateFile(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_nlink == 1 && st.st_uid == geteuid() &&
           !(st.st_mode & 0077) && st.st_size >= 0;
}
bool setup(OSProjectFile& f, const char* folder, const char* digest, bool create) {
    if (!folder || !*folder || !digest || strlen(digest) != 64 ||
        strspn(digest, "0123456789abcdef") != 64) return false;
    f.name = std::string(digest) + ".prefix";
    if (create && mkdir(folder, 0700) && errno != EEXIST) return false;
    f.dir = open(folder, safe | O_RDONLY | O_DIRECTORY);
    struct stat st{};
    if (f.dir < 0 || fstat(f.dir, &st) || !S_ISDIR(st.st_mode) ||
        st.st_uid != geteuid() || (st.st_mode & 0077)) return false;
    f.lock = openat(f.dir, ".oscilla-prefix-v1.writer", safe | O_RDWR | (create ? O_CREAT : 0), 0600);
    if (f.lock < 0 || fstat(f.lock, &st) || !privateFile(st) ||
        flock(f.lock, LOCK_EX | LOCK_NB)) return false;
    // Only a dead writer can leave this entry under our lock. A read never
    // removes files. Reject unexpected links rather than following them.
    if (!create) return true;
    if (fstatat(f.dir, pending, &st, AT_SYMLINK_NOFOLLOW))
        return errno == ENOENT;
    return privateFile(st) && !unlinkat(f.dir, pending, 0);
}

// Reserve room for the old entry and the entire encrypted replacement. Other
// scopes are never silently deleted. The host can evict with os_project_forget.
bool room(const OSProjectFile& f, uint64_t remaining) {
    int copy = dup(f.dir);
    if (copy < 0) return false;
    DIR* index = fdopendir(copy);
    if (!index) { close(copy); return false; }
    bool ok = true;
    for (;;) {
        errno = 0;
        auto* item = readdir(index);
        if (!item) { ok = !errno; break; }
        const char* name = item->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..") || !strcmp(name, ".oscilla-prefix-v1.writer")) continue;
        struct stat st{};
        if (fstatat(f.dir, name, &st, AT_SYMLINK_NOFOLLOW) || !privateFile(st) ||
            uint64_t(st.st_size) > remaining) { ok = false; break; }
        remaining -= uint64_t(st.st_size);
    }
    closedir(index);
    return ok;
}
}

OSProjectFile *os_project_open(const char *folder, const char *scope, uint64_t budget, uint64_t planned) {
    try {
        if (!budget || budget > SIZE_MAX || planned > budget) return nullptr;
        auto f = std::make_unique<OSProjectFile>();
        if (!setup(*f, folder, scope, planned != 0)) return nullptr;
        if (planned) {
            if (!room(*f, budget - planned)) return nullptr;
            f->file = openat(f->dir, pending, safe | O_CREAT | O_EXCL | O_WRONLY, 0600);
            if (f->file < 0) return nullptr;
            f->writing = true;
            f->size = size_t(planned);
        } else {
            f->file = openat(f->dir, f->name.c_str(), safe | O_RDONLY);
            struct stat st{};
            if (f->file < 0 || fstat(f->file, &st) || !privateFile(st) ||
                !st.st_size || uint64_t(st.st_size) > budget) return nullptr;
            f->size = size_t(st.st_size);
        }
        return f.release();
    } catch (...) { return nullptr; }
}
size_t os_project_size(OSProjectFile *f) { return f ? f->size : 0; }
namespace {
bool transfer(OSProjectFile* f, void* ptr, size_t length, bool writing) {
    if (!f || !ptr || !length || writing != f->writing || length > f->size - f->position) return false;
    auto* p = static_cast<uint8_t*>(ptr);
    while (length) {
        ssize_t n = writing ? write(f->file, p, length) : read(f->file, p, length);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; length -= size_t(n); f->position += size_t(n);
    }
    return true;
}
}
bool os_project_read(OSProjectFile *f, void *dst, size_t n) { return transfer(f, dst, n, false); }
bool os_project_write(OSProjectFile *f, const void *src, size_t n) {
    return transfer(f, const_cast<void*>(src), n, true);
}
#ifdef OS_ARCHIVE_TEST
static bool failNextSync = false;
void os_project_simulate_failed_dir_sync() { failNextSync = true; }
#endif
bool os_project_flush_pending(OSProjectFile *f) {
    if (!f || !f->writing || f->position != f->size) return false;
    // No transfer is legal once the planned byte count has been reached.
    f->flushed = fsync(f->file) == 0;
    return f->flushed;
}
int os_project_publish(OSProjectFile *f) {
    if (!f || !f->writing || f->position != f->size ||
        (!f->flushed && !os_project_flush_pending(f))) return 0;
    f->flushed = false;
    // Under the private directory's writer lease, recheck the entry we
    // are about to rename. The transfer count alone cannot detect truncation.
    struct stat live{}, named{};
    if (!f->ownsPending(live, named) || !privateFile(live) || !privateFile(named) ||
        uint64_t(live.st_size) != f->size || uint64_t(named.st_size) != f->size) return 0;
    if (renameat(f->dir, pending, f->dir, f->name.c_str())) return 0;
    f->writing = false;
#ifdef OS_ARCHIVE_TEST
    if (failNextSync) {
        failNextSync = false;
        return 2;
    }
#endif
    return fsync(f->dir) == 0 ? 1 : 2;
}
void os_project_close(OSProjectFile *f) { delete f; }
OSProjectFile *os_project_forget(const char *folder, const char *scope) {
    try {
        auto f = std::make_unique<OSProjectFile>();
        if (!setup(*f, folder, scope, true)) return nullptr;
        if (unlinkat(f->dir, f->name.c_str(), 0) && errno != ENOENT) return nullptr;
        if (fsync(f->dir)) return nullptr;
        return f.release();
    } catch (...) { return nullptr; }
}
