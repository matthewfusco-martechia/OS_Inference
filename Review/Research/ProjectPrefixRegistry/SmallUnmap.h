// CPU fixture only. Require the logical length but release just one test page.
#pragma once
#include <sys/mman.h>
extern "C" int release_fixture_page(void*,size_t);
#define munmap release_fixture_page
