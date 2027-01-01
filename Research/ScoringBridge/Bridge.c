#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "Bridge.h"
#include <CommonCrypto/CommonDigest.h>
#include <crt_externs.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if PY_MAJOR_VERSION != 3 || PY_MINOR_VERSION != 9 || PY_MICRO_VERSION != 6
#error Require the separately reviewed 3.9.6 headers
#endif
#define SDK269 "/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework/Versions/3.9"
#define FRAME269 SDK269 "/Python3"
#define LIB269 SDK269 "/lib/python3.9"
#define ZIP269 SDK269 "/lib/python39.zip"
#define DYN269 LIB269 "/lib-dynload"
#define FRAME_SHA "caae3ded5fe6331598285f1b3a32922d12db9004a72b59bfaacd6087ff01457d"

enum phase { COLD, STARTING, READY, SCORING, HELD, FIXTURE_DONE, SCORED,
             DRAINED_SCORE, DRAINED_DENIED, DRAINED_FIXTURE, RETIRE_FAILED, COMMITTED };
static int interpreter_ready;
static _Atomic int state = COLD;
static int move269(int from, int to) {
    return atomic_compare_exchange_strong(&state, &from, to);
}
int32_t orchard269_revoke(void) {
    int s = atomic_load(&state);
    while (s != HELD && s != DRAINED_DENIED && s != DRAINED_FIXTURE && s != COMMITTED && s != RETIRE_FAILED) {
        int veto = s == DRAINED_SCORE ? DRAINED_DENIED : HELD;
        if (atomic_compare_exchange_strong(&state, &s, veto)) return 1;
    }
    return 0; /* No claim of retracting a completed operation or draining a task. */
}
static int32_t refused(void) { (void)orchard269_revoke(); return 0; }

/* A reviewed owner must supply an independently retained post-link seal. A self-hash
   computed here cannot be its own expected value. No variable, argument or descriptor. */
struct seal269 { char path[PATH_MAX]; char sha[65]; };
static int trusted_seal(struct seal269 *seal) { (void)seal; return 0; }

static int same(const struct stat *a, const struct stat *b) {
    return a->st_dev==b->st_dev && a->st_ino==b->st_ino && a->st_size==b->st_size &&
        a->st_uid==b->st_uid && a->st_mode==b->st_mode && a->st_nlink==b->st_nlink &&
        a->st_ctimespec.tv_sec==b->st_ctimespec.tv_sec &&
        a->st_ctimespec.tv_nsec==b->st_ctimespec.tv_nsec &&
        a->st_mtimespec.tv_sec==b->st_mtimespec.tv_sec &&
        a->st_mtimespec.tv_nsec==b->st_mtimespec.tv_nsec;
}
static int image(const char *path, const char *pin) {
    char real[PATH_MAX];
    struct stat a,b;
    if (!realpath(path,real) || strcmp(real,path) || lstat(path,&a) ||
        !S_ISREG(a.st_mode) || a.st_nlink!=1 || a.st_uid!=getuid() || (a.st_mode&0022) ||
        a.st_size<=0 || a.st_size>(512LL<<20)) return 0;
    int fd=open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
    if (fd<0) return 0;
    CC_SHA256_CTX ctx;
    unsigned char buf[16384], hash[32];
    int ok=!fstat(fd,&b) && same(&a,&b) && CC_SHA256_Init(&ctx);
    off_t left=a.st_size;
    while (ok && left>0) {
        size_t ask=left>(off_t)sizeof(buf) ? sizeof(buf) : (size_t)left;
        ssize_t got=read(fd,buf,ask);
        ok=got>0 && CC_SHA256_Update(&ctx,buf,(CC_LONG)got);
        if (ok) left-=got;
    }
    ok=ok && !left && CC_SHA256_Final(hash,&ctx) && !fstat(fd,&b) && same(&a,&b)
       && !lstat(path,&b) && same(&a,&b);
    if (close(fd)) return 0;
    const char *hex="0123456789abcdef";
    for (int i=0;ok && i<32;i++)
        ok=pin[2*i]==hex[hash[i]>>4] && pin[2*i+1]==hex[hash[i]&15];
    return ok && !pin[64];
}
static int identity(const struct seal269 *seal) {
    char path[PATH_MAX], real[PATH_MAX];
    uint32_t n=sizeof(path);
    Dl_info app,framework,gil;
    if (!memchr(seal->path,0,sizeof(seal->path)) || seal->path[0]!='/' ||
        _NSGetExecutablePath(path,&n) || !realpath(path,real) || strcmp(real,seal->path) ||
        !dladdr((const void *)&orchard269_start,&app) || app.dli_fbase!=_dyld_get_image_header(0) ||
        !app.dli_fname || !realpath(app.dli_fname,real) || strcmp(real,seal->path) ||
        !dladdr((const void *)&Py_InitializeFromConfig,&framework) ||
        !dladdr((const void *)&PyGILState_Ensure,&gil) || framework.dli_fbase!=gil.dli_fbase ||
        !framework.dli_fname || !realpath(framework.dli_fname,real) || strcmp(real,FRAME269))
        return 0;
    return image(FRAME269,FRAME_SHA) && image(seal->path,seal->sha);
}
static int isolated(void) {
    for (char **p=*_NSGetEnviron();*p;p++)
        if (!strncmp(*p,"DYLD_",5) || !strncmp(*p,"PYTHON",6)) return 0;
    struct stat st;
    return lstat(ZIP269,&st)<0 && errno==ENOENT;
}
static int text_is(PyObject *x,const char *s) {
    Py_ssize_t n=0;
    const char *actual=x && PyUnicode_CheckExact(x) ? PyUnicode_AsUTF8AndSize(x,&n) : NULL;
    return actual && n>=0 && (size_t)n==strlen(s) && !memcmp(actual,s,(size_t)n);
}
static int runtime(const char *executable) {
    PyObject *paths=PySys_GetObject("path"), *flags=PySys_GetObject("flags");
    if (!paths || !PyList_CheckExact(paths) || PyList_Size(paths)!=3 || !flags ||
        !text_is(PyList_GetItem(paths,0),ZIP269) || !text_is(PyList_GetItem(paths,1),LIB269) ||
        !text_is(PyList_GetItem(paths,2),DYN269) ||
        !text_is(PySys_GetObject("executable"),executable) ||
        !text_is(PySys_GetObject("prefix"),SDK269)) return 0;
    const char *required[]={"isolated","no_site","ignore_environment","dont_write_bytecode","no_user_site"};
    for (size_t i=0;i<5;i++) {
        PyObject *flag=PyObject_GetAttrString(flags,required[i]);
        int ok=flag && PyLong_AsLong(flag)==1;
        Py_XDECREF(flag);
        if (!ok) return 0;
    }
    return !PyErr_Occurred();
}

static struct seal269 product;
static int32_t start_locked280(void) {
    if (!move269(COLD,STARTING) || !pthread_main_np() || !trusted_seal(&product) ||
        !isolated() || !identity(&product) || Py_IsInitialized() ||
        strncmp(Py_GetVersion(),"3.9.6 ",6)) return refused();
    PyPreConfig pre;
    PyPreConfig_InitIsolatedConfig(&pre);
    pre.utf8_mode=1;
    if (PyStatus_Exception(Py_PreInitialize(&pre))) return refused();
    PyConfig c;
    PyConfig_InitIsolatedConfig(&c);
    c.parse_argv=c.site_import=c.user_site_directory=c.install_signal_handlers=0;
    c.use_environment=c.write_bytecode=c.configure_c_stdio=c.pathconfig_warnings=0;
    c.module_search_paths_set=1;
#define CHECK269(x) do { if (PyStatus_Exception(x)) goto fail; } while (0)
#define SET269(field,value) CHECK269(PyConfig_SetBytesString(&c,&c.field,value))
    SET269(program_name,product.path);
    SET269(executable,product.path);
    SET269(base_executable,product.path);
    SET269(home,SDK269);
    SET269(prefix,SDK269);
    SET269(base_prefix,SDK269);
    SET269(exec_prefix,SDK269);
    SET269(base_exec_prefix,SDK269);
    CHECK269(PyWideStringList_Append(&c.module_search_paths,L"" ZIP269));
    CHECK269(PyWideStringList_Append(&c.module_search_paths,L"" LIB269));
    CHECK269(PyWideStringList_Append(&c.module_search_paths,L"" DYN269));
    CHECK269(PyWideStringList_Append(&c.argv,L""));
    if (atomic_load(&state)!=STARTING) goto fail;
    CHECK269(Py_InitializeFromConfig(&c));
    PyConfig_Clear(&c);
    interpreter_ready=1;
    int ok=runtime(product.path);
    PyErr_Clear();
    (void)PyEval_SaveThread(); /* No GIL held across Swift calls or awaits. */
    if (!ok || !identity(&product) || !move269(STARTING,READY)) return refused();
    return 1;
fail:
    PyConfig_Clear(&c);
    return refused(); /* terminal; never retry a partial initialization */
}

static const char *const numbers[16]={
    "slot","lookupEnabled","reused","prefixUsed","processed","generated","activeTokens","activeBytes",
    "auditedRows","width","sharedTokens","sharedBytes","privateTokens","agentPrivateBytes","privateBytes","allocatedBytes"
};
static const char *const digests[4]={"prompt","usageDigest","auditedDigest","donorDigest"};
static int put(PyObject *kw,const char *key,PyObject *value) {
    if (!value) return 0;
    int ok=PyDict_SetItemString(kw,key,value)==0;
    Py_DECREF(value);
    return ok;
}
static PyObject *parameters(const uint64_t *v,const uint8_t *d,const uint32_t *ids) {
    PyObject *kw=PyDict_New(), *tokens=NULL;
    if (!kw) return NULL;
    if (!put(kw,"project",PyUnicode_FromString("orchard")) ||
        !put(kw,"session",PyUnicode_FromString("agent_b")) ||
        !put(kw,"role",PyUnicode_FromString("agent_b"))) goto fail;
    for (int i=0;i<16;i++)
        if (!put(kw,numbers[i],i==1 ? PyBool_FromLong((long)v[i]) :
                 PyLong_FromUnsignedLongLong(v[i]))) goto fail;
    for (int i=0;i<4;i++)
        if (!put(kw,digests[i],PyUnicode_FromStringAndSize((const char *)(d+64*i),64))) goto fail;
    tokens=PyTuple_New(28);
    if (!tokens) goto fail;
    for (int i=0;i<28;i++) {
        PyObject *token=PyLong_FromUnsignedLong(ids[i]);
        if (!token || PyTuple_SetItem(tokens,i,token)<0) goto fail; /* steals reference */
    }
    if (PyDict_SetItemString(kw,"ids",tokens)) goto fail;
    Py_DECREF(tokens);
    return kw;
fail:
    Py_XDECREF(tokens);
    Py_DECREF(kw);
    return NULL;
}
static int fixture_only(PyObject *kw) {
    /* One synthetic automatic position. No grant, source module or tokenizer. */
    const uint64_t expected[]={1,1,6144,6144,2048,28,8219,8219ULL*46080,8219,2048,
        6144,6144ULL*46080,2075,2075ULL*46080,2075ULL*46080,8704ULL*46080};
    if (PyDict_Size(kw)!=24 || !text_is(PyDict_GetItemString(kw,"project"),"orchard") ||
        !text_is(PyDict_GetItemString(kw,"session"),"agent_b") ||
        !text_is(PyDict_GetItemString(kw,"role"),"agent_b")) return 0;
    for (int i=0;i<16;i++) {
        PyObject *x=PyDict_GetItemString(kw,numbers[i]);
        if (!x || (i==1 ? x!=Py_True :
                   (!PyLong_CheckExact(x) || PyLong_AsUnsignedLongLong(x)!=expected[i]))) return 0;
    }
    for (int i=0;i<4;i++) {
        char want[65];
        memset(want,"abbc"[i],64);
        want[64]=0;
        if (!text_is(PyDict_GetItemString(kw,digests[i]),want)) return 0;
    }
    PyObject *tokens=PyDict_GetItemString(kw,"ids");
    if (!tokens || !PyTuple_CheckExact(tokens) || PyTuple_Size(tokens)!=28) return 0;
    for (int i=0;i<28;i++)
        if (PyLong_AsLong(PyTuple_GetItem(tokens,i))!=(i==27 ? 151645 : 8)) return 0;
    return !PyErr_Occurred();
}

/* No installation surface. These would be owner-private strong references,
   supplied only by independently authenticated common.bind inside this interpreter. */
static PyObject *candidate_type,*scorer,*record;
static int bound_score(PyObject *kw) {
    if (!candidate_type || !scorer || !record || atomic_load(&state)!=SCORING) return 0;
    PyObject *args=PyTuple_New(0);
    if (!args) return 0;
    PyObject *input=PyObject_Call(candidate_type,args,kw);
    Py_DECREF(args);
    if (!input) return 0;
    PyObject *answer=NULL;
    if (atomic_load(&state)==SCORING)
        answer=PyObject_CallMethod(scorer,"independentScore","OO",record,input);
    int ok=answer==Py_True && !PyErr_Occurred();
    Py_XDECREF(answer);
    Py_DECREF(input);
    return ok;
}

static int32_t once269(int fixture,const uint64_t *v,size_t nv,const uint8_t *d,size_t nd,
                       const uint32_t *ids,size_t count) {
    if (!move269(READY,SCORING) || !v || !d || !ids || nv!=16 || nd!=256 || count!=28 ||
        v[0]>3 || v[1]>1 || !isolated() || !identity(&product)) return refused();
    for (size_t i=0;i<nd;i++)
        if (!((d[i]>='0' && d[i]<='9') || (d[i]>='a' && d[i]<='f'))) return refused();
    for (size_t i=0;i<count;i++) if (ids[i]>=151936) return refused();
    PyGILState_STATE gil=PyGILState_Ensure();
    int ok=0;
    if (atomic_load(&state)==SCORING && runtime(product.path)) {
        PyObject *kw=parameters(v,d,ids);
        if (kw) {
            ok=fixture ? fixture_only(kw) : bound_score(kw);
            Py_DECREF(kw);
        }
    }
    if (PyErr_Occurred()) ok=0;
    PyErr_Clear();
    PyGILState_Release(gil);
    if (!ok || !identity(&product) || !move269(SCORING,fixture ? FIXTURE_DONE : SCORED)) return refused();
    return fixture ? 2 : 1;
}
/* Single synchronous lane, including access to interpreter_ready and all strong
   references. Revocation never takes this gate, waits for the GIL or frees storage. */
static atomic_flag lane280 = ATOMIC_FLAG_INIT;
static int enter280(void) {
    return !atomic_flag_test_and_set_explicit(&lane280,memory_order_acquire);
}
static void leave280(void) {
    atomic_flag_clear_explicit(&lane280,memory_order_release);
}

int32_t orchard269_start(void) {
    if (!enter280()) return refused();
    int32_t status=start_locked280();
    leave280();
    return status;
}
static int32_t run280(int fixture,const uint64_t *v,size_t n,const uint8_t *d,size_t b,
                      const uint32_t *ids,size_t k) {
    if (!enter280()) return refused();
    int32_t status=once269(fixture,v,n,d,b,ids,k);
    leave280();
    return status;
}
int32_t orchard269_fixture(const uint64_t *v,size_t n,const uint8_t *d,size_t b,const uint32_t *ids,size_t k) {
    return run280(1,v,n,d,b,ids,k);
}
int32_t orchard269_score(const uint64_t *v,size_t n,const uint8_t *d,size_t b,const uint32_t *ids,size_t k) {
    return run280(0,v,n,d,b,ids,k);
}

/* Serial owner only, after the Swift borrowed-buffer scopes have ended.
   -1 unconfirmed, 0 drained and refused, 1 drained and score pending, 2 fixture only.
   No finalization, no implicit retry, no authorization based on this status. */
int32_t orchard280_retire(void) {
    if (!enter280()) { refused(); return -1; }
    int status=-1;
    int prior=atomic_load(&state);
    if (prior==DRAINED_DENIED || prior==COMMITTED || prior==DRAINED_FIXTURE) {
        status=0;
    } else if (prior==DRAINED_SCORE) {
        /* A second retirement attempt cannot mint another pending score. */
        refused();
        status=0;
    } else if (interpreter_ready &&
               (prior==HELD || prior==READY || prior==SCORED || prior==FIXTURE_DONE)) {
        int eligible=(prior==SCORED);
        if (!eligible && prior!=FIXTURE_DONE) refused();
        PyGILState_STATE gil=PyGILState_Ensure();
        int clean=!PyErr_Occurred();
        PyErr_Clear();
        /* All three belong to this bridge. An installer must own distinct +1s. */
        Py_CLEAR(scorer);
        Py_CLEAR(record);
        Py_CLEAR(candidate_type);
        if (PyErr_Occurred()) clean=0;
        PyErr_Clear();
        PyGILState_Release(gil);
        if (!clean) {
            atomic_store(&state,RETIRE_FAILED);
        } else if (eligible && move269(SCORED,DRAINED_SCORE)) {
            status=1;
        } else if (prior==FIXTURE_DONE && move269(FIXTURE_DONE,DRAINED_FIXTURE)) {
            status=2;
        } else {
            atomic_store(&state,DRAINED_DENIED);
            status=0;
        }
    } else {
        refused();
    }
    leave280();
    return status;
}

/* Only the current authorized owner may call inside its serialized close. */
int32_t orchard280_commit(void) {
    if (!enter280()) return refused();
    int32_t ok=move269(DRAINED_SCORE,COMMITTED);
    if (!ok) refused();
    leave280();
    return ok;
}
