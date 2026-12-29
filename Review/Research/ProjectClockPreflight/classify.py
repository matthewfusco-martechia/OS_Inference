"""Passive fixed-code classifier. No runner imports, launch API or diagnostic arguments."""
from hashlib import sha256
from pathlib import Path


R = Path(__file__).resolve().parents[1]
PINS = {
    "ProjectClockBuild/guard.py":"b7164d288f1ca74f9e25d8f3ea6269ab782a70dc7adcb7ef56dd1504d714670d",
    "ProjectClockBuild/build.py":"ba7ac0af52032704536c0d2e1d946d1b05512e494648e302b4b57b6bb20b50bb",
    "ProjectBackendObserver/observer.py":"48986da7f6ae1d6f4add010c0af6ec9992f709dde0c2d832eb76371a715685d3",
    "ProjectBackendObserver/replay.py":"42233fdc8122af86a30fca43533a6d0b0c929927387b2a974e4377e08651d36f",
}
GUARD, BUILD, OBS, REPLAY = [str(R/k) for k in PINS]


def current():
    try:
        return all((R/k).resolve(strict=True)==R/k and sha256((R/k).read_bytes()).hexdigest()==h
                   for k,h in PINS.items())
    except Exception:
        return False


def code(error):
    """Use the original exception at its catching boundary. Never stringify it."""
    if not current():
        return "SOURCE_DRIFT"
    if not isinstance(error,BaseException):
        return "NO_TRACE"
    t = error.__traceback__
    if t is None:
        return "NO_TRACE"
    scope = "UNKNOWN"
    while t is not None:
        c, line = t.tb_frame.f_code,t.tb_lineno
        path,fn = c.co_filename,c.co_name
        if path==GUARD and fn=="main":
            if 222<=line<=228:
                scope = "WORKER_BOOT"
            elif 230<=line<=236:
                scope = "PARENT_SETUP"
            elif line==237:
                scope = "PARENT_VERIFY_BEFORE"
            elif line==245:
                scope = "PARENT_SUPERVISION"
            elif line==248:
                scope = "PARENT_VERIFY_AFTER"
        elif path==GUARD and fn=="guarded":
            scope = "WORKER_BIND"
        elif path==OBS and scope.startswith("WORKER_"):
            if fn=="main":
                scope = "WORKER_ROOT" if line in (425,426) else "WORKER_ARGUMENTS"
            elif fn=="live":
                scope = {345:"WORKER_EXISTS",346:"WORKER_HOST",347:"WORKER_INVENTORY",
                         348:"WORKER_TOKENIZER",349:"WORKER_PLAN",353:"WORKER_DOCUMENT",
                         355:"WORKER_HEALTH_OR_COUNT",356:"WORKER_MKDIR",
                         357:"WORKER_WRITE",358:"WORKER_REPORT"}.get(line,"WORKER_OTHER")
            elif fn=="inventory" and 51<=line<=90:
                if line<=58:
                    scope="WORKER_MANIFEST"
                elif line<=77:
                    scope="WORKER_FILE_SET"
                elif line<=82:
                    scope="WORKER_REDIRECT_OR_TYPE"
                elif line<=88:
                    scope="WORKER_DIGEST_OR_FILE"
                else:
                    scope="WORKER_ASSET_DRIFT"
            elif fn=="prepared":
                scope="WORKER_DOCUMENT"
        elif path==REPLAY and fn=="tokenizer" and scope=="WORKER_TOKENIZER":
            if line==70:
                scope="WORKER_TOKENIZER_FILE"
            elif line==71:
                scope="WORKER_TOKENIZER_IDENTITY"
            elif line==72:
                scope="WORKER_TOKENIZER_PARSE"
            elif line>=75:
                scope="WORKER_TOKENIZER_DECODE"
        t = t.tb_next
    return scope


if __name__=="__main__":
    # The command is a source check. Never invoke a worker or inspect its environment.
    print("SOURCE_MATCH" if current() else "SOURCE_DRIFT")
