"""Compare published README tables to archived metrics. No ML dependencies."""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    return json.loads((RESULTS / path).read_text(encoding="utf8"))


def check(row, values):
    numbers = [float(x) for x in re.findall(r'\b\d+\.\d{4}\b', row)]
    expected = [m[k] for m in values for k in ("d1", "abs_rel", "rmse")]
    if len(numbers) != len(expected) or any(abs(x-y) > 0.0000501 for x,y in zip(numbers,expected)):
        raise ValueError(f"Table mismatch: {row}\nArchived metrics: {expected}")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    doc = (ROOT / 'README.md').read_text(encoding='utf8')

    def table(section, count):
        rows = [r for r in doc.split('### '+section+' ',1)[1].splitlines() if r.startswith('|')]
        return rows[2:2+count]

    paths = ['phase1/{}_'+v+'.json' for v in ('dav2_rel','dav2_metric','fuse')]
    paths += ['final/eval/main_'+v+'_{}.json' for v in ('nogate','gated')]
    paths.append('exp_gate_only/eval/gateonly_{}.json')
    for row, path in zip(table('12.1',6), paths, strict=True):
        data = [read(path.format(c)) for c in ('clean','night','degrade')]
        if [d['num_frames_evaluated'] for d in data] != [4680,1051,4680]:
            raise ValueError(path)
        check(row, [d['metrics'] for d in data])
    for row, mode in zip(table('11.1',4), ('learned','spatial_mean','fixed_0.5','fixed_0.52'), strict=True):
        data = read('paper_check/gate_only_spatial_'+mode+'.json')['conditions']
        check(row, [data[c] for c in ('clean','lowlight','blur','both','night1')])
    with (RESULTS/'final/degradation_curve.csv').open(newline='') as f:
        curve = {(r['variant'],r['gamma']):r for r in csv.DictReader(f)}
    for row, v in zip(table('12.2',4), ('dav2_rel','fuse_orig','nogate','gated'), strict=True):
        values = []
        for g in ('1.0','1.5','2.2'):
            d = read(f'final/eval/curve_{v}_g{g}.json')
            if d['num_frames_evaluated'] != 500 or any(float(curve[v,g][k]) != d['metrics'][k] for k in ('d1','abs_rel','rmse')):
                raise ValueError((v,g))
            values.append(d['metrics'])
        check(row, values)
    print('Verified 150 metric values across the main, Gate-Only ablation and degradation tables.')


if __name__ == '__main__':
    main()
