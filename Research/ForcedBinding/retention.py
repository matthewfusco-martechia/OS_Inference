"""One forced-00 digest handoff. Requires independently authenticated private custody.
No supervisor, command, payload storage, new lock or grant.
"""
from contextlib import contextmanager
import json
import os
import stat


def need(ok,label):
    if not ok:raise ValueError(label)


@contextmanager
def directory(path):
    need(path.resolve(strict=True)==path,'directory alias')
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        original=os.fstat(fd)
        def check():
            current=path.lstat()
            need(os.path.samestat(original,current) and stat.S_IMODE(current.st_mode)==0o700
                 and current.st_uid==os.geteuid() and path.resolve(strict=True)==path,'directory drift')
        check()
        yield fd
        check()
    finally:os.close(fd)


def hooks(root, records, commitment, *, project, retain_pin, consume_pin):
    """Inject the existing reads/writes, trusted current projection and external custody."""
    read,append,encode,digest,valid=(records[n] for n in ('_read','_append','canonical','digest','valid'))

    def exchange(spend,action,cut,previous,request):
        need(action=='forced-00' and valid(cut) and valid(previous)
             and type(request) is str and request.isascii() and request.isdecimal()
             and 1<=len(request)<=22,'action key')
        key=(action,cut,previous,request)
        name='claim-'+request
        marker=encode(dict(version=1,key=key))
        with directory(root) as fd:
            if spend:
                # Enter only after the original outer claim. The slot is never reopened.
                append(fd,'spent',marker)
                pin=consume_pin(*key)
                need(valid(pin),'missing independent pin')
                claim=read(fd,name)
                need(digest(claim)==pin,'independent pin')
            else:
                try:os.stat('spent',dir_fd=fd,follow_symlinks=False)
                except FileNotFoundError:pass
                else:raise ValueError('spent')
            trust,events=project(*key)
            anchor=commitment(*key,trust,events)
            need(valid(anchor),'invalid commitment')
            raw=encode(dict(version=1,key=key,anchor=anchor))
            if spend:
                need(raw==claim and read(fd,'spent')==marker,'evidence changed')
            else:
                append(fd,name,raw)
                pin=retain_pin(*key,digest(raw))
                need(pin==digest(raw),'independent retention')
            need(read(fd,name)==raw,'claim changed')
        return trust,events,anchor

    def retain(action,cut,previous,request):
        return exchange(False,action,cut,previous,request)

    def consume(action,cut,previous,request):
        return exchange(True,action,cut,previous,request)

    return retain,consume


def witness(root,records):
    """External custodian's side only. Caller authenticates current request and exclusive custody."""
    read,append,encode,valid=(records[n] for n in ('_read','_append','canonical','valid'))

    def access(spend,key,pin=None):
        action,cut,previous,request=key
        need(action=='forced-00' and valid(cut) and valid(previous) and
             type(request) is str and request.isascii() and request.isdecimal() and
             1<=len(request)<=22,'external key')
        name='retained-'+request
        with directory(root) as fd:
            if spend:
                append(fd,'consumed',encode(dict(key=key)))
            else:
                need(valid(pin),'external pin')
                try:os.stat('consumed',dir_fd=fd,follow_symlinks=False)
                except FileNotFoundError:pass
                else:raise ValueError('external spent')
                append(fd,name,encode(dict(key=key,pin=pin)))
            raw=read(fd,name)
            if spend:
                value=json.loads(raw)
                need(type(value) is dict,'external record')
                pin=value.get('pin')
            need(valid(pin) and raw==encode(dict(key=key,pin=pin)),'external context')
        return pin

    def retain_pin(action,cut,previous,request,pin):
        return access(False,(action,cut,previous,request),pin)

    def consume_pin(action,cut,previous,request):
        return access(True,(action,cut,previous,request))

    return retain_pin,consume_pin

def simulated_pair(local, separate, records, commitment, project):
    """For synthetic replay only. Two directories do not establish independent custody."""
    need(local != separate and local not in separate.parents and separate not in local.parents,
         'distinct stores')
    with directory(local) as left, directory(separate) as right:
        identities = [os.fstat(left), os.fstat(right)]
        need(not os.path.samestat(*identities), 'aliased stores')
    retain_pin, consume_pin = witness(separate, records)

    def check():
        for path, original in zip((local, separate), identities):
            need(os.path.samestat(original, path.lstat()), 'replaced store')

    def bound(fn):
        def call(*args):
            check()
            values = fn(*args)
            check()
            return values
        return call

    first, second = hooks(local, records, commitment,
                          project=project,
                          retain_pin=bound(retain_pin), consume_pin=bound(consume_pin))
    return bound(first), bound(second)
