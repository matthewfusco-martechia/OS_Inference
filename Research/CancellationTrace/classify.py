"""Source projection only. No process control, seal issuance or runtime authority."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "e371110a0190e0f2bb9bfca57f87998cfdf8620e6d7172c2fc368f4183530dac"
SUFFIX = "/lab295/trial/program/cancel284"


def need(ok):
    if not ok:
        raise ValueError("startup293 drift")


def upstream(app, seal, env):
    need(type(env) is tuple and not env and type(app) is str and type(seal) is str)
    need(app.endswith(SUFFIX) and seal == app[:-len(SUFFIX)] + "/lab295/trial/anchor/approved")
    path = HERE / "adapter.py"
    need(path.resolve(strict=True) == path and path.stat().st_nlink == 1)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == BASE)
    ns = {"__file__": str(path)}
    exec(compile(raw, str(path), "exec"), ns)
    return ns["materials"](app, seal, env)


HOOK = '''static _Atomic int first293;
static int veto293(int n) {
    int empty=0;
    (void)atomic_compare_exchange_strong(&first293,&empty,n);
    return 1;
}
#define BAD293(n,x) ((x) ? veto293(n) : 0)
#define OK293(n,x) ((x) ? 1 : !veto293(n))
__attribute__((visibility("hidden"))) int32_t orchard293_reason(void);
int32_t orchard293_reason(void) {
    int n=atomic_load(&first293);
    return n>=4 && n<=214 ? n : 2;
}
'''


def derive(base):
    codes = {0:"complete synthetic denial trace", 2:"unclassified bootstrap refusal",
             3:"trace failed after startup"}
    out = {k:v.decode("ascii") for k,v in base.items()}
    history = []

    def edit(old, new, start="", end="", key="Bridge.c", count=1):
        text = out[key]
        lo = text.index(start)
        hi = text.index(end,lo) if end else len(text)
        region = text[lo:hi]
        need(region.count(old)==count)
        changed = region.replace(old,new,1)
        out[key] = text[:lo]+changed+text[hi:]
        history.append((key,lo,changed,region))

    def mark(n, label):
        need(n not in codes and 4<=n<=214)
        codes[n] = label

    def group(start,end,first,lines,extra=0,offset=""):
        # B marks a true refusal condition, O a required truth. The optional
        # prefix@operand@suffix form disambiguates repeated source expressions.
        for i,line in enumerate(lines.strip().splitlines()):
            kind,label,expr = line.split("|",2)
            n=first+i
            mark(n,{0:"",40:"program ",24:"framework "}[extra]+label)
            if extra:
                mark(n+extra, ("seal " if extra==40 else "app ")+label)
            num=str(n)+offset
            need(kind in ("B","O"))
            expr=expr.replace("~","||").replace("\\nEND","\n")
            prefix,term,suffix=expr.split("@") if "@" in expr else ("",expr,"")
            wrapped = ("BAD293" if kind=="B" else "OK293")+"("+num+","+term+")"
            edit(prefix+term+suffix,prefix+wrapped+suffix,start,end,count=2 if n==114 else 1)

    edit("#include <dirent.h>",HOOK+"#include <dirent.h>")
    edit("int32_t orchard269_start(void);","int32_t orchard293_reason(void);\nint32_t orchard269_start(void);",key="Probe.h")
    edit("exit(2)","exit(orchard293_reason())",key="Probe.swift")
    group("int32_t orchard269_start(void) {","static int32_t run280",4,"B|startup lane busy|!enter280()")
    group("static int32_t start_locked280","static const char *const numbers",5,"""
B|cold to starting|!move269(COLD,STARTING)
B|main thread|!pthread_main_np()
B|interpreter already initialized|Py_IsInitialized()
B|python version|strncmp(Py_GetVersion(),"3.9.6 ",6)
B|python preinitialize|PyStatus_Exception(Py_PreInitialize(&pre))
B|lost starting state|atomic_load(&state)!=STARTING
B|starting to ready|!move269(STARTING,READY)
""")
    group("static int context287","static int match287",12,"""
B|effective uid|getuid()!=geteuid()
B|effective gid|getgid()!=getegid()
B|argument count|*_NSGetArgc()!=1
B|argument vector|@!argv@ ~
B|missing argv zero|!argv[0]
B|argv zero mismatch|strcmp(argv[0],app287)
B|extra argument|argv[1]
B|environment vector|@!env@ ~
B|executable path query|_NSGetExecutablePath(image_name,&len)
B|raw executable path|strcmp(image_name,app287)
B|expected environment missing|@!env[i]@ ~
B|environment mismatch|strcmp(env[i],env287[i])
O|nonempty environment|@!env[i]@;
""")
    edit("static int only287(int fd,const char *name)", "static int only287(int fd,const char *name,int delta)")
    edit("only287(parent,name)", "only287(parent,name,expected ? 40 : 0)")
    group("static int only287","static int inspect287",25,"""
B|directory duplicate descriptor|other<0
B|directory stream|!dir
O|directory read|!errno
O|missing entry|found==1
B|unexpected entry|strcmp(e->d_name,name)
B|duplicate entry|found++
O|directory stream close|!closedir(dir)
""",40,"+delta")
    group("static int inspect287","static int snapshot287",32,"""
B|canonicalization|!realpath(path,real)
B|canonical mismatch|strcmp(path,real)
B|root open|parent<0
B|component open|child<0
B|component close|@err@)
B|directory stat|fstat(parent,out)
B|directory type|!S_ISDIR(out->st_mode)
B|directory mode|(out->st_mode&07777)!=0700
B|directory uid|out->st_uid!=getuid()
B|entry stat|fstatat(parent,name,out+1,AT_SYMLINK_NOFOLLOW)
B|file type|!S_ISREG(out[1].st_mode)
B|file uid|out[1].st_uid!=getuid()
B|file links|out[1].st_nlink!=1
B|file mode|(out[1].st_mode&07777)!=(expected ? 0400 : 0500)
B|empty|out[1].st_size<=0
B|oversize|out[1].st_size>(512LL<<20)
B|file open|fd<0
B|opened stat|~ @fstat(fd,&check)@
B|opened identity|!match287(out+1,&check)
O|final descriptor stat|!fstat(fd,&check)
O|final descriptor identity|OK293(51+(expected ? 40 : 0),!fstat(fd,&check)) && @match287(out+1,&check)@ &&
O|final path stat|!lstat(path,&check)
O|final path identity|@match287(out+1,&check)@ &&
O|final directory stat|!fstat(parent,&check)
O|final directory identity|match287(out,&check)
B|file close|close(fd)
B|directory close|@close(parent)@)
""",40,"+(expected ? 40 : 0)")
    group("static int inspect287","static int snapshot287",99,r"""
B|seal length|out[1].st_size!=65
B|seal read|pread(fd,raw,sizeof(raw),0)!=65
B|seal terminator|raw[64]!='\n'
O|seal lowercase hex|(('0'<=raw[i] && raw[i]<='9') || ('a'<=raw[i] && raw[i]<='f'))
""")
    group("static int snapshot287","static int sealed287",103,"""
O|directory collision|(s[0].st_dev!=s[2].st_dev || s[0].st_ino!=s[2].st_ino)
B|seal drift|memcmp(expected,seal->sha,65)
B|program path drift|strcmp(seal->path,app287)
""")
    for i,name in enumerate(("program directory","program","seal directory","seal")):
        mark(106+i,name+" metadata drift")
    edit("!match287(retained287+i,now+i)","BAD293(106+(int)i,!match287(retained287+i,now+i))")
    group("static int identity(const struct seal269 *seal) {","static int isolated",110,"""
B|unterminated program name|!memchr(seal->path,0,sizeof(seal->path))
B|relative program name|seal->path[0]!='/'
B|dyld path|_NSGetExecutablePath(path,&n)
B|dyld realpath|!realpath(path,real)
B|dyld mismatch|@strcmp(real,seal->path)@ ~
B|app symbol|!dladdr((const void *)&orchard269_start,&app)
B|app base|app.dli_fbase!=_dyld_get_image_header(0)
B|app filename|!app.dli_fname
B|app realpath|!realpath(app.dli_fname,real)
B|app mismatch|@strcmp(real,seal->path)@ ~
B|initialize symbol|!dladdr((const void *)&Py_InitializeFromConfig,&framework)
B|GIL symbol|!dladdr((const void *)&PyGILState_Ensure,&gil)
B|python base|framework.dli_fbase!=gil.dli_fbase
B|framework filename|!framework.dli_fname
B|framework realpath|!realpath(framework.dli_fname,real)
B|framework mismatch|strcmp(real,FRAME269)
""")
    group("static int image(","static int identity(const struct seal269 *seal) {",130,r"""
B|canonicalization|!realpath(path,real)
B|path mismatch|strcmp(real,path)
B|path stat|lstat(path,&a)
B|type|!S_ISREG(a.st_mode)
B|links|a.st_nlink!=1
B|uid|a.st_uid!=getuid()
B|mode|(a.st_mode&0022)
B|empty|a.st_size<=0
B|size|a.st_size>(512LL<<20)
B|open|fd<0
O|initial descriptor stat|int ok=@!fstat(fd,&b)@
O|initial identity|@same(&a,&b)@ && CC_SHA256_Init
O|hash init|CC_SHA256_Init(&ctx)
O|read|got>0
O|hash update|CC_SHA256_Update(&ctx,buf,(CC_LONG)got)
O|unread bytes|!left
O|hash final|CC_SHA256_Final(hash,&ctx)
O|final descriptor stat| && @!fstat(fd,&b)@
O|final descriptor identity| && @same(&a,&b)@\nEND
O|final path stat|!lstat(path,&b)
O|final path identity|@same(&a,&b)@;
B|close|close(fd)
O|digest|pin[2*i]==hex[hash[i]>>4] && pin[2*i+1]==hex[hash[i]&15]
O|digest length|!pin[64]
""",24,"+(strcmp(path,app287)==0 ? 24 : 0)")
    group("static int isolated(","static int text_is(",178,"""
B|dyld selector|!strncmp(*p,"DYLD_",5)
B|python selector|!strncmp(*p,"PYTHON",6)
O|zip path present|lstat(ZIP269,&st)<0
O|zip lookup error|errno==ENOENT
""")
    group("static int runtime(","static struct seal269 product",182,"""
B|sys.path missing|!paths
B|sys.path type|!PyList_CheckExact(paths)
B|sys.path length|PyList_Size(paths)!=3
B|sys.flags missing|!flags
B|zip entry|!text_is(PyList_GetItem(paths,0),ZIP269)
B|library entry|!text_is(PyList_GetItem(paths,1),LIB269)
B|extension entry|!text_is(PyList_GetItem(paths,2),DYN269)
B|sys.executable|!text_is(PySys_GetObject("executable"),executable)
B|sys.prefix|!text_is(PySys_GetObject("prefix"),SDK269)
O|python exception|!PyErr_Occurred()
""")
    for i,name in enumerate(("isolated","no_site","ignore_environment","dont_write_bytecode","no_user_site")):
        mark(192+i,"missing "+name)
        mark(197+i,"wrong "+name)
    edit("flag && PyLong_AsLong(flag)==1","OK293(192+(int)i,flag) && OK293(197+(int)i,PyLong_AsLong(flag)==1)")
    edit("#define CHECK269(x) do { if (PyStatus_Exception(x))","#define CHECK269(n,x) do { if (BAD293(n,PyStatus_Exception(x)))")
    edit("#define SET269(field,value) CHECK269(","#define SET269(n,field,value) CHECK269(n,")
    for i,name in enumerate(("program_name","executable","base_executable","home","prefix","base_prefix","exec_prefix","base_exec_prefix")):
        mark(202+i,"configure "+name)
        edit("SET269("+name+",","SET269("+str(202+i)+","+name+",")
    for i,name in enumerate(("ZIP269","LIB269","DYN269","argv","initialize")):
        mark(210+i,"configure "+name)
        call='PyWideStringList_Append(&c.module_search_paths,L"" '+name if i<3 else ("PyWideStringList_Append(&c.argv" if i==3 else "Py_InitializeFromConfig")
        edit("CHECK269("+call,"CHECK269("+str(210+i)+","+call)
    result={k:v.encode("ascii") for k,v in out.items()}
    for key,lo,changed,region in reversed(history):
        need(out[key][lo:lo+len(changed)]==changed)
        out[key]=out[key][:lo]+region+out[key][lo+len(changed):]
    need({k:v.encode("ascii") for k,v in out.items()}==base)
    return result,dict(sorted(codes.items()))


def materials(executable,seal,environment=()):
    return derive(upstream(executable,seal,environment))[0]


def statuses():
    return derive(upstream("/synthetic"+SUFFIX,"/synthetic/lab295/trial/anchor/approved",()))[1]


def verify(files,executable,seal,environment=()):
    need(type(files) is dict and all(type(x) is bytes for x in files.values()) and files==materials(executable,seal,environment))
    pins={k:sha256(v).hexdigest() for k,v in files.items()}
    return dict(sha256=sha256(json.dumps(pins,sort_keys=True,separators=(",",":")).encode()).hexdigest(),launch=False,authority=False,runtime_verified=False)
