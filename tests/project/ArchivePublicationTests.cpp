// Test native file publication with four opaque bytes in a new temporary
// directory. No model, keys or platform archive implementation are required.
#include "ArchiveIO.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {
void check(bool ok, int line) {
    if (ok) return;
    std::fprintf(stderr, "Archive publication check failed at line %d\n", line);
    std::exit(1);
}
#define CHECK(ok) check((ok), __LINE__)
using File = std::unique_ptr<OSProjectFile, decltype(&os_project_close)>;
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string folder(argv[1]), scope(64, 'a');
    CHECK(mkdir(folder.c_str(), 0700) == 0);
    const auto pending = folder + "/.oscilla-prefix-v1.pending";
    auto prepare = [&](const char* bytes) {
        File f(os_project_open(folder.c_str(), scope.c_str(), 8, 4), os_project_close);
        CHECK(f && os_project_write(f.get(), bytes, 4));
        return f;
    };
    auto current = [&](const char* bytes) {
        File f(os_project_open(folder.c_str(), scope.c_str(), 8, 0), os_project_close);
        char data[4]{};
        CHECK(f && os_project_size(f.get()) == 4 && os_project_read(f.get(), data, 4));
        CHECK(std::memcmp(data, bytes, 4) == 0);
    };

    CHECK(os_project_publish(prepare("prev").get()) == 1);
    current("prev");
    CHECK(!os_project_open(folder.c_str(), scope.c_str(), 7, 4)); // Both generations must fit.
    for (off_t bad : {2, 5}) {
        auto f = prepare("next");
        CHECK(truncate(pending.c_str(), bad) == 0);
        CHECK(os_project_publish(f.get()) == 0);
        f.reset();
        current("prev");
    }
    {
        auto f = prepare("next");
        CHECK(chmod(pending.c_str(), 0644) == 0);
        CHECK(os_project_publish(f.get()) == 0);
    }
    current("prev");
    {
        auto f = prepare("next");
        // Replacing the name with a different file of identical size must
        // neither publish that file nor remove it when closing the old one.
        CHECK(unlink(pending.c_str()) == 0);
        int other = open(pending.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        CHECK(other >= 0 && write(other, "else", 4) == 4 && !close(other));
        CHECK(os_project_publish(f.get()) == 0);
        f.reset();
        current("prev");
        CHECK(unlink(pending.c_str()) == 0);
    }
    CHECK(os_project_publish(prepare("next").get()) == 1);
    current("next");
    os_project_simulate_failed_dir_sync();
    CHECK(os_project_publish(prepare("last").get()) == 2);
    current("last"); // Visible now. Durability remains unknown.
    std::puts("PASS native publication identity, length, permissions, quota, rollback and directory sync");
}
