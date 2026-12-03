import subprocess, time, os, json, sys
BUDGET=float(sys.argv[1]) if len(sys.argv)>1 else 270; SEC=34; t0=time.time()
runs=[(s,f) for s in ['sequence','random'] for f in range(3)]
for s,f in runs:
    d=os.path.join(os.environ['POLYP_WORKDIR'],'runs','E9',s,f'fold{f}')
    if os.path.exists(f'{d}/summary.json'): continue
    left=BUDGET-(time.time()-t0)-25
    done=0
    if os.path.exists(f'{d}/log.csv'): done=sum(1 for _ in open(f'{d}/log.csv'))-1
    need=12-done
    n=int(left//SEC)
    if n<1: break
    args=['python','-m','src.train','--exp','P9','--mode','e9','--scheme',s,'--fold',str(f),'--lr','2e-4']
    if done>0 or os.path.exists(f'{d}/last.pt'): args.append('--resume')
    if n<need+1: args+=['--stop_after',str(n)]   # +1: chừa thời gian dự đoán ngoài phần
    r=subprocess.run(args,capture_output=True,text=True,cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    last=[l for l in r.stdout.splitlines() if l.startswith('epoch=')][-1:]
    print(s,f,'->', 'XONG' if os.path.exists(f'{d}/summary.json') else f'dừng ở {last}', (r.stderr.strip().splitlines() or [''])[-1][:120] if r.returncode else '')
    if not os.path.exists(f'{d}/summary.json'): break
