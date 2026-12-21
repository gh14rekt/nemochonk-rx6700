#!/usr/bin/env python3
"""Read-only paging/I/O witness; no cache flushing and no profiler injection."""
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stop-file',required=True);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args()
start=time.monotonic()
with Path(a.out).open('x',buffering=1) as f:
    while time.monotonic()-start<a.seconds and not Path(a.stop_file).exists():
        row={'time':time.time(),'monotonic':time.monotonic(),'processes':[]}
        for k in Path('/sys/class/kfd/kfd/proc').iterdir():
            if not k.name.isdigit():continue
            q=Path('/proc')/k.name
            try:
                st=(q/'stat').read_text().rsplit(') ',1)[1].split()
                io=dict((x.split(':',1)[0],int(x.split(':',1)[1])) for x in (q/'io').read_text().splitlines())
                row['processes'].append({'pid':int(k.name),'state':st[0],'minflt':int(st[7]),'majflt':int(st[9]),
                    'utime':int(st[11]),'stime':int(st[12]),'rss_pages':int(st[21]),'io':io})
            except (OSError,ValueError,IndexError) as e:row['error']=type(e).__name__
        row['diskstats']=[x.split() for x in Path('/proc/diskstats').read_text().splitlines() if x.split()[2] in ('sda','nvme0n1')]
        f.write(json.dumps(row)+'\n');time.sleep(1)
