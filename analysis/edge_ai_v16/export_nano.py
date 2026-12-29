"""Optional author check. Read the original cumulative ZIP without extracting or executing it."""
import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SHA = '3964cfeae3ed5ab0bb1586df810c0a0c515d0d72347c6c65a257f0069ae4f196'
archive = Path(sys.argv[1])
if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
    raise ValueError("Wrong cumulative input")
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=False)
z = ZipFile(archive)

def read(path):
    return json.loads(z.read('records/' + path + '.json'))

def window(w, t0):
    row = {k: w[k] for k in ('kind','label','n','units','quality','service') if k in w}
    for prefix, keys in [('', ('a','b')), ('process_', ('launch','exit'))]:
        if prefix + 'total_J' in w:
            row.update({k: w[k] - t0 for k in keys})
    if w['kind'] == 'request':
        row['active'] = [[v[k+'_mono_ns']-t0 for k in ('start','end')] for v in w['windows']]
    return row

studies = sorted(x.split('/')[1] for x in z.namelist()
                 if re.fullmatch(r'records/[a-z0-9]+/completed.json', x))
records, expected = {}, {}
for study in studies:
    final = read(study+'/completed')
    accepted = read(study+'/accepted_1')
    if not (accepted['service'] and final['service_ok'] and final['independent_unit']=='block'):
        raise ValueError(study)
    folder = study + '/' + accepted['folder'] + '/'
    for path, digest in accepted['raw'].items():
        if hashlib.sha256(z.read('records/'+folder+path)).hexdigest() != digest:
            raise ValueError('Archive integrity failure')
    expected[study] = final['blocks']
    traces = {}
    for i in range(1,len(final['blocks'])+1):
        name = study + '_' + str(i)
        prefix = folder + f'block{i:02d}/'
        t0, t1 = read(prefix+'ends')
        raw = z.read('records/'+prefix+'telemetry.tsv')
        samples = [(int(line.split()[0])-t0, float(m[1])) for line in raw.splitlines()
                   if (m := re.search(rb'\bVDD_IN\s+([\d.]+)\s*mW\b', line))]
        times, power = map(np.array,zip(*samples))
        dt = np.diff(times)
        if not (0 < dt.min() and dt.max() <= 300000000 and
                np.array_equal(power, power.astype(np.uint16))):
            raise ValueError(name)
        traces[name+'_dt'] = dt.astype('<u4')
        traces[name+'_mW'] = power.astype('<u2')
        records[name] = dict(first=int(times[0]),end=t1-t0,
                             windows=[window(w,t0) for w in read(prefix+'windows')])
    np.savez_compressed(dest/f'nano_{study}.npz', **traces)
for key, data in [('windows',records),('expected',expected)]:
    (dest/f'nano_{key}.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
print(len(studies),'studies',len(records),'blocks')
