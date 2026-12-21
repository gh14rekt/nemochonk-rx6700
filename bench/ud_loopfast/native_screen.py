#!/usr/bin/env python3
"""Bounded native-protocol model discriminator; these are not AgentOps tests."""
import hashlib,json,os,queue,subprocess,sys,threading,time,traceback
from pathlib import Path
root,fixture,*command=sys.argv[1:]
root=Path(root);root.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,os.environ['UD_TOOLS'])
from strata_tokenizer import Tokenizer
tokenizer=Tokenizer.from_dir(Path(os.environ['UD_TOKENIZER']))
cases={x['id']:x['ids'] for x in json.loads(Path(fixture).read_bytes())}
diagnostic=os.environ.get('UD_DIAGNOSTIC')=='1'
stop=threading.Event()
def monitor():
    cards=sorted(Path('/sys/class/drm').glob('card[1-4]/device'))
    with (root/'resources.jsonl').open('w',buffering=1) as f:
        while not stop.is_set():
            row={'time':time.time(),'gpus':{}}
            for d in cards:
                try:row['gpus'][d.parent.name]={k:int((d/k).read_text()) for k in ('mem_info_vram_used','gpu_busy_percent')}
                except OSError as e:row['error']=str(e)
            f.write(json.dumps(row)+'\n');stop.wait(1)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
with (root/'engine.log').open('w') as err,(root/'requests.jsonl').open('w',buffering=1) as out,(root/'inputs.jsonl').open('w',buffering=1) as inp:
    p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
    q=queue.Queue()
    def pump():
        for line in p.stdout:q.put((time.monotonic(),line.strip()))
        q.put((time.monotonic(),None))
    threading.Thread(target=pump,daemon=True).start()
    def line(timeout=900):
        t,s=q.get(timeout=timeout)
        if s is None or s.startswith(('ERR ','FATAL ')):raise RuntimeError(s or 'engine stopped')
        return t,s.split()
    def send(s):p.stdin.write(s+'\n');p.stdin.flush()
    options='seed=12345 temperature=0 penalty_last_n=128 penalty_repeat=1.08 spec_min_p=0'
    def gen(tag,ids,cap,retain=False):
        inp.write(json.dumps({'tag':tag,'n':len(ids),'cap':cap,'retain':retain,'ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()})+'\n')
        err.write('UD_REQUEST_START '+tag+'\n');err.flush()
        start=time.monotonic();send(f'GEN {cap} {options} ckpt={int(retain)} '+','.join(map(str,ids)))
        tokens=[];first=None;resume=None;reused=None
        while True:
            t,words=line()
            if not words:continue
            if words[0]=='T':
                if first is None:first=t
                tokens.append(int(words[1]))
            elif words[0]=='RESUME':resume=int(words[1])
            elif words[0]=='REUSED':reused=int(words[1])
            elif words[0]=='PP':(root/'progress.txt').write_text(tag+' '+' '.join(words)+'\n')
            elif words[0]=='DONE':break
        assert tokens and len(tokens)==int(words[1]) and len(ids)==int(words[2]),(tag,words)
        assert words[5] in ('stop','length') and resume==reused==int(words[8]),(tag,words)
        row={'tag':tag,'n':len(ids),'tokens':tokens,'text':tokenizer.decode(tokens),'finish':words[5],
             'resume':resume,'pp_ms':float(words[3]),'tg_ms':float(words[4]),'ttft_ms':(first-start)*1000,
             'wall_ms':(t-start)*1000,'accepted':int(words[6]),'offered':int(words[7]),'cap':cap}
        out.write(json.dumps(row)+'\n');err.write('UD_REQUEST_END '+tag+'\n');err.flush()
        (root/'progress.txt').write_text(tag+' DONE\n')
        return row
    try:
        info={}
        while True:
            _,words=line()
            if words and words[0]=='INFO':info.update(x.split('=',1) for x in words[1:] if '=' in x)
            if words and words[0]=='READY':
                assert words[:3]==['READY','393216','stop'],words
                break
        (root/'info.json').write_text(json.dumps(info,indent=2)+'\n')
        for key,value in {'context':'393216','prefill_cap':'4096','loop_prefill_credits':'4','mtp_max':'2'}.items():assert info.get(key)==value,(key,info)
        gen('warm',cases['C04'],8)
        gen('coding-C04',cases['C04'],192 if diagnostic else 1536)
        if not diagnostic:gen('instruction-I01',cases['I01'],256)
        gen('lookup-I06',cases['I06'],1 if diagnostic else 128)
        if not diagnostic:
            gen('cache-detour',cases['C04'],1)
            prefix=cases['I06'][:-32]
            prime=gen('cache-prime',prefix,1,True);assert prime['resume']==0,prime
            live=gen('cache-live32',cases['I06'],128)
            assert live['resume']==len(prefix),live
            gen('cache-remount-detour',cases['C04'],1)
            restored=gen('cache-restored32',cases['I06'],128,True)
            assert restored['resume']==len(prefix),restored
            for k in ('tokens','finish','resume','accepted','offered'):assert live[k]==restored[k],k
        send('QUIT');assert p.wait(timeout=90)==0
        (root/'protocol-pass.json').write_text(json.dumps({'pass':True,'diagnostic':diagnostic,'semantic_success_claim':False})+'\n')
    except BaseException as e:
        (root/'error.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()})+'\n');raise
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        stop.set();thread.join(timeout=5)
