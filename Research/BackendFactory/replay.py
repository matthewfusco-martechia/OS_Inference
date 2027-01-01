"""Reproduce the three CPU checks in an empty directory on a Mac. No model required."""
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
overlay = runpy.run_path(str(HERE / 'overlay.py'))
CHECKS = (
    ('factory', 'FactoryTests.cpp', 'PASS per-open mock checks'),
    ('prefix', 'ProjectPrefixTests.cpp', 'PASS project prefix geometry, streaming, isolation, cancellation, drain and chat admission'),
    ('combined', 'CombinedResumeTests.cpp', 'PASS 16 synthetic resume traces, original positions and callback order'),
)


def material():
    base = overlay['original']()
    parts = overlay['render']()
    for path in ('include/OscillaEngine.h', 'include/OscillaProjectBudget.h'):
        parts[Path(path).name] = base[path]
    parts['FactoryTests.cpp'] = overlay['checked'](
        HERE / 'FactoryTests.cpp', '6ba37d71fe5eab6e860113e4196fbf2e46842192b2f7ebe7738df16e5bca1a97')
    for name, digest in overlay['TESTS'].items():
        parts[Path(name).name] = overlay['checked'](overlay['ROOT'] / name, digest)
    if len(parts) != 9 or parts['FactoryTests.cpp'][:10] != b'// Link ag':
        raise ValueError('source inventory or fixture mismatch')
    return parts


def commands(src, out):
    for name, source, expected in CHECKS:
        flags = ['-DOS_PROJECT_COMBINED'] if name == 'combined' else ['-Wall', '-Wextra', '-Werror']
        inputs = ['Engine.cpp']
        if name != 'factory':
            inputs.append('ProjectPrefix.cpp')
        binary = str(out / name)
        yield (['clang++', '-std=c++17', *flags, '-I', str(src)] +
               [str(src / f) for f in inputs + [source]] + ['-o', binary]), 25, b''
        yield [binary] + ([str(src / source)] if name == 'factory' else []), 5, (expected + '\n').encode()


def main():
    parts = material()
    with tempfile.TemporaryDirectory(prefix='oscilla-factory-') as tmp:
        root = Path(tmp).resolve()
        src, out = root / 'src', root / 'out'
        src.mkdir(mode=0o700)
        out.mkdir(mode=0o700)
        for name, data in parts.items():
            with (src / name).open('xb') as stream:
                stream.write(data)
        env = dict(PATH='/usr/bin:/bin', TMPDIR=str(root), LC_ALL='C')
        for argv, limit, expected in commands(src, out):
            result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                                    timeout=limit, env=env, cwd=root)
            if result.returncode or result.stdout != expected or result.stderr:
                raise RuntimeError(Path(argv[0]).name, result.returncode, result.stdout, result.stderr)
            if expected:
                print(result.stdout.decode().strip())
        if {p.name for p in out.iterdir()} != {x[0] for x in CHECKS}:
            raise RuntimeError('unexpected build products')


if __name__ == '__main__':
    main()
