"""Small C++17 charge and retention cross-check with no Swift, MLX or engine build."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import FunctionType

HERE=Path(__file__).resolve().parent
I=runpy.run_path(str(HERE/"inventory.py"))
A=I["pinned"]("ProjectWidthAdmission/check.py",I["ADMISSION"])
PINS={
    "WidthAdmission.cpp":"a32991dbc921234963bc3ae5222248927287a9899743113c06a22dd14f9552ec",
    "WidthAdmission.h":"d348fda377b072c9b154295fbf2b8aae86480fa3035a06d9a09a40e70cb19a77",
    "test.cpp":"c56bfbb1c8b46a19879d685930a14cb716cca891c2f1d5162a33177dc0c9a606",
}


def crosscheck(engine):
    # Redirect the pre-existing portable test to a private source-only copy.
    # The only changed constants are the two natural output lengths.
    with TemporaryDirectory(dir=HERE,prefix=".cpu-") as temp:
        d=Path(temp)
        for filename,pin in PINS.items():
            data=A["pinned"](A["HERE"]/filename,pin)
            if filename=="test.cpp":
                old=b"natural?17u:64u,natural?31u:64u"
                I["require"](data.count(old)==1)
                data=data.replace(old,b"natural?28u:64u,natural?28u:64u")
            (d/filename).write_bytes(data)
        fn=A["compile_cpu"]
        _,lines=FunctionType(fn.__code__,dict(fn.__globals__,HERE=d))(engine.resolve(strict=True))
    fields={"row":[],"held":[],"checks":[]}
    for line in lines:
        tag,*ints=line.split()
        if tag in fields and (tag=="checks" or int(ints[0]) in I["INDICES"]):
            fields[tag].append([int(v) for v in ints])
    digest=I["digest"](I["encode"](fields["row"]))
    I["require"](digest==I["VECTORS"] and fields["row"]==I["vectors"]() and
                 len(fields["row"])==11 and len(fields["checks"])==1 and fields["checks"][0][0]>100)
    expected=[[idx,I["plan"](i)["retained_rows"],I["plan"](i)["active_rows"]]
              for i,idx in enumerate(I["INDICES"])]
    I["require"](expected==fields["held"])
    return dict(cpu_only=True,assertions=fields["checks"][0][0],admission_vectors_sha256=digest,
                admissions=11,parent_index_stored_active=expected,dispatch_authorized=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,default=HERE.parents[1]/"Sources/OscillaEngine")
    print(json.dumps(crosscheck(parser.parse_args().engine),sort_keys=True))
