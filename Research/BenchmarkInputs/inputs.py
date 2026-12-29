"""Offline input identity checks for moving a research checkout. No launch authority."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

REVIEW = Path(__file__).resolve().parents[2] / "Review"
PLANS = {
    "ac-02/data/records/plan.json": "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440",
    "fit-8192-01/data/plan.json": "44c618b627e7d9c1dfda161a2c3c0a5664e24c44d5123be9792031c674730bbe",
    "order-01/data/plan.json": "f4be20c2b73875909398f2d2683a71af58c9f9f49e9f817310acd25499959680",
}
# This identifies the reviewed queue wrapper. It does not take its lock.
SUPERVISOR = "216a374e5f5ac4e5259744086b6f049e85b117aaab195e6e8855e9ce7dbc7a78"
BASES = {
    "OS_PROJECT_ADMISSION": {
        "Sources/OscillaEngine/ProjectPrefix.cpp": "df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
        "Sources/OscillaEngine/Metal/MetalBackend.mm": "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
        "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift": "d33e6621949dd6aee07252e07752e0fd6b4970142b568dda704a9df1ad0dffba",
    },
    "OS_QWEN_PREFILL": {
        "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift": "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
        "Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift": "2b4ae838c396c11148a3ccd0fad929b8ed07cd40fc7d7ba2199d917d0eb386ce",
    },
}
BUNDLES = {
    "OscillaSessionKit": (2, "9eddfaef4012965ce096e755959de9d4a081d86310570a6f40d7da4f95968c39"),
    "sourcem5extended": (4, "2131ea6bbc5139a9c1f3de673d0ccc404291b18e805f4c39e973667ffd65264b"),
    "sourcem5attnl": (15, "57947c7581259d8fa2b5544934abb6dc9efbf8826a6b97316deab8ddd3ba446e"),
}
ROLES = {
    "project": ("OS_PROJECT_ADMISSION", "OS_PROJECT_OBJECTS"),
    "order": ("OS_QWEN_PREFILL", "OS_ORDER_OBJECTS"),
    "fresh": ("OS_PBENCH",),
}
LIMIT = 128 << 20


class Mismatch(ValueError):
    """Short fixed codes. Do not reveal absolute paths or raw file contents."""


def require(ok, reason):
    if not ok:
        raise Mismatch(reason)


def stamp(st):
    return (st.st_mode, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)


class Inventory:
    """Recheck file and directory identities at the end of the audit."""

    def __init__(self):
        self.seen = {}
        self.files = 0

    def remember(self, path, before):
        require(stamp(path.lstat()) == before == self.seen.setdefault(path, before), "changed_input")

    def directory(self, path):
        require(path.is_absolute() and path.resolve(strict=True) == path, "noncanonical_directory")
        info = path.lstat()
        require(stat.S_ISDIR(info.st_mode), "expected_directory")
        self.remember(path, stamp(info))
        return path

    def read(self, path, pin=None, *, document=False):
        require(path.is_absolute() and path.resolve(strict=True) == path, "noncanonical_file")
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode), "expected_file")
        require(0 < info.st_size <= (4 << 20 if document else LIMIT), "file_size")
        before = stamp(info)
        h = sha256()
        raw = bytearray()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            require(stamp(os.fstat(stream.fileno())) == before, "replaced_file")
            total = 0
            while chunk := stream.read(1 << 20):
                total += len(chunk)
                require(total <= info.st_size, "growing_file")
                h.update(chunk)
                if document:
                    raw.extend(chunk)
            require(total == info.st_size and stamp(os.fstat(stream.fileno())) == before, "changed_file")
        self.remember(path, before)
        digest = h.hexdigest()
        require(pin is None or digest == pin, "digest_mismatch")
        self.files += 1
        return json.loads(raw) if document else digest

    def close(self):
        for path, before in self.seen.items():
            require(path.resolve(strict=True) == path, "moved_input")
            self.remember(path, before)


def anchors(audit, review=REVIEW):
    bank = review / "docs/prefill/project-cycle2/evidence"
    ac, fit, order = [audit.read(bank / path, pin, document=True) for path, pin in PLANS.items()]
    assets = fit["assets"]
    require(assets["checkpoint_sha256"] == ac["checkpoint"]["checkpoint_sha256"] ==
            order["checkpoint"], "different_checkpoint")
    require(assets["inputs_sha256"] == ac["checkpoint"]["inputs_sha256"] == order["inputs"]
            and len(order["inputs"]) == 10, "different_model_inputs")
    project = fit["build"]["release"]
    # The original collector uses the sorted object list. A directory name or
    # even all twenty filenames would accept the wrong release.
    other = dict(zip(sorted(project), order["objects"], strict=True))
    require(len(project) == 20 and sum(project[k] != other[k] for k in project) == 19, "object_roles")
    variants = {}
    for group in ac["variants"].values():
        for entry in group.values():
            name, value = entry["build"], entry["binary"]
            require(variants.setdefault(name, value) == value, "binary_drift")
    require(len(variants) == 6, "binary_inventory")
    return {
        "OS_PROJECT_OBJECTS": project, "OS_ORDER_OBJECTS": other,
        "OS_PBENCH": {f"{name}/oscilla": digest for name, digest in variants.items()},
        "OS_PROJECT_QUEUE": {"exclusive.sh": SUPERVISOR, "fixtures/manifest.json": assets["manifest_sha256"]},
        "harness": ac["parent_files"],
    }


def objects(audit, directory, files):
    for name, expected in files.items():
        audit.read(directory / name, expected)


def swift_bundle(audit, directory, n, digest):
    root = audit.directory(directory)
    records = sorted(root.glob("*.swift"))
    require(len(records) == n, "swift_inventory")
    source = "".join(f"{p.name} {audit.read(p)}\n" for p in records)
    require(sha256(source.encode()).hexdigest() == digest, "swift_digest")


def fixtures(audit, queue, expected):
    data = queue / "fixtures"
    plan = audit.read(data / "manifest.json", expected, document=True)
    cases = plan["cases"]
    require(len(cases) == len({c["path"] for c in cases}) == 22, "fixture_inventory")
    for case in cases:
        path = Path(case["path"])
        require(case["size"] in (8192, 32704) and len(path.parts) == 2 and
                path.parts[0] == str(case["size"]) and path.name == case["name"] + ".json",
                "fixture_scope")
        audit.read(data / path, case["sha256"])


def inspect(family, env):
    audit = Inventory()
    scope = "evidence"
    required = tuple(ROLES) if family == "all" else (family,)
    try:
        require(all(k in ROLES for k in required), "family")
        specs = anchors(audit)
        scope = "OS_PROJECT_QUEUE"
        roots = {}
        keys = [scope, *(key for role in required for key in ROLES[role])]
        for key in keys:
            scope = key
            require(bool(env.get(key)), "unset")
            path = audit.directory(Path(env[key]))
            require(path not in roots.values(), "aliased_roles")
            roots[key] = path
        scope = "OS_PROJECT_QUEUE"
        queue = roots[scope]
        audit.read(queue / "exclusive.sh", specs[scope]["exclusive.sh"])
        for family_name in required:
            for key in ROLES[family_name]:
                scope = key
                objects(audit, roots[key], BASES[key] if key in BASES else specs[key])
            if family_name == "project":
                scope = "fixtures"
                fixtures(audit, queue, specs["OS_PROJECT_QUEUE"]["fixtures/manifest.json"])
            if family_name == "fresh":
                scope = "harness"
                objects(audit, REVIEW / "scripts", specs["harness"])
                for name, (count, pin) in BUNDLES.items():
                    scope = name
                    swift_bundle(audit, roots["OS_PBENCH"] / name, count, pin)
        scope = "final_inspection"
        audit.close()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        return dict(matched=False, family=family, component=scope,
                    reason=str(exc) if isinstance(exc, Mismatch) else "unreadable_or_invalid",
                    can_launch=False)
    return dict(matched=True, family=family, files=audit.files, can_launch=False,
                checkpoint_files_read=0, device_checked=False, launch_performed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=(*ROLES, "all"))
    result = inspect(parser.parse_args().family, os.environ)
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result["matched"] else 1)
