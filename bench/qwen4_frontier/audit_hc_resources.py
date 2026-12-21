#!/usr/bin/env python3
"""CPU-only AMDGPU code-object/resource audit. Never initializes a GPU.

Copy into a private temporary directory because llvm-objdump --offloading writes
bundle files next to its input. Remove that entire directory after preserving JSON.
"""
import argparse, collections, hashlib, json, pathlib, re, shutil, subprocess, tempfile
p=argparse.ArgumentParser();p.add_argument('binary',type=pathlib.Path);p.add_argument('out',type=pathlib.Path)
p.add_argument('--llvm',type=pathlib.Path,default=pathlib.Path('/opt/rocm/core-7.14/lib/llvm/bin'));p.add_argument('--keep',default='')
a=p.parse_args()
def run(tool,*args):return subprocess.check_output([str(a.llvm/tool),*map(str,args)],text=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
report=dict(binary=str(a.binary),binary_sha256=sha(a.binary),method='CPU-only LLVM code-object metadata/static ISA; not measured occupancy',kernels=[])
with tempfile.TemporaryDirectory(prefix='qwen4-hc-resource-') as tmp:
    source=pathlib.Path(tmp)/'payload';shutil.copyfile(a.binary,source)
    extracted=run('llvm-objdump','--offloading',source)
    for path in re.findall(r'^Extracting offload bundle: (.+)$',extracted,re.M):
        f=pathlib.Path(path)
        if 'amdgcn' not in f.name:continue
        note=run('llvm-readelf','-n',f);asm=run('llvm-objdump','-d','--mcpu=gfx906',f)
        parts=re.split(r'^([0-9a-f]+) <([^>]+)>:\n',asm,flags=re.M);ops={}
        for i in range(1,len(parts),3):
            c=collections.Counter()
            for line in parts[i+2].splitlines():
                match=re.match(r'\s+([a-z][a-z0-9_]+)\s',line)
                if match:c[match[1]]+=1
            ops[parts[i+1]]=c
        for section in note.split('  - .args:')[1:]:
            fields={k:v.strip() for k,v in re.findall(r'^    \.([a-z_0-9]+):\s*(.*)$',section,re.M)}
            symbol=fields.get('name','');name=run('llvm-cxxfilt',symbol).strip()
            if a.keep and not re.search(a.keep,name):continue
            row={k:int(fields[k]) for k in ('group_segment_fixed_size','private_segment_fixed_size','sgpr_count','vgpr_count','sgpr_spill_count','vgpr_spill_count','wavefront_size','max_flat_workgroup_size') if k in fields}
            c=ops.get(symbol,{})
            row.update(name=name,symbol=symbol,code_object_sha256=sha(f),static_instructions=sum(c.values()),
                       static_fmac=sum(v for k,v in c.items() if k.startswith('v_fmac_f32')),
                       static_dot4_i32_i8=c.get('v_dot4_i32_i8',0),
                       static_dot2_f32_f16=sum(v for k,v in c.items() if k.startswith('v_dot2_f32_f16')),
                       static_fma_mix_f32=c.get('v_fma_mix_f32',0),
                       static_exec_branches=c.get('s_cbranch_execz',0)+c.get('s_cbranch_execnz',0),
                       static_saveexec=sum(v for k,v in c.items() if 'saveexec' in k),static_barriers=c.get('s_barrier',0))
            report['kernels'].append(row)
if not report['kernels']:raise SystemExit('no matching AMDGPU kernel metadata')
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
