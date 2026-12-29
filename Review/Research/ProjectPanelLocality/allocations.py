"""Secondary review only. Inspect the output buffers retained across the timed interval."""
import json


def review(raw):
    # Call only after the frozen primary replay has validated the complete streams.
    rows = [json.loads(line) for line in raw.splitlines()[40:]]
    expected = {(layer, width) for layer in (0,19,38) for width in (2048,2047,2044,2043)}
    if len(rows)!=12 or {(r["layer"],r["m"]) for r in rows}!=expected:
        raise ValueError("missing allocation evidence")
    result = {}
    for n, shapes in ((8192,(2048,2047)),(32704,(2044,2043))):
        # Short: gate, up, activation, down. Long: activation, down.
        # The all-roles group also returns Q, O, K and V. BF16 has two bytes.
        ffn = (3 if n==8192 else 1)*17408 + 5120
        flags = []
        seen = 0
        for row in (r for r in rows if r["m"] in shapes):
            for series, width in (("ffn",ffn), ("all",ffn+2*5120+2*1024)):
                nominal = 2*row["m"]*width
                timings = row["times"][series]
                if len(timings)!=10 or [t[0] for t in timings]!=[0,1,0,1,1,0,1,0,0,1]:
                    raise ValueError("incomplete allocation pairs")
                for i,(arm,_,delta) in enumerate(timings):
                    if type(delta) is not int or delta <= 0:
                        raise ValueError("unexpected growth")
                    seen += 1
                    if delta < nominal:
                        flags.append(dict(layer=row["layer"],m=row["m"],series=series,arm=arm,index=i,
                                          warm=i<2,nominal_output_bytes=nominal,net_growth_bytes=delta))
        result[str(n)] = dict(observations=seen,below_nominal=flags,needs_review=bool(flags))
    return result
