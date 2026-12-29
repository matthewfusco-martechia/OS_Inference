// Test TUs only. Normal calls hit the real mmap and munmap with exact arguments.
#pragma once
#include <sys/mman.h>
extern "C" void *record_map(void *,size_t,int,int,int,off_t);
extern "C" int record_unmap(void *,size_t);
#define mmap record_map
#define munmap record_unmap
