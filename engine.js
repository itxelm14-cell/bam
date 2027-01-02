/* BAM song engine: split a full mix into vocals / drums / bass / everything else, listen to each part,
   then line the song's notes up with the recording (or write notes where there are none).
   The outside code (ONNX Runtime, the Demucs model, Basic Pitch, LAME) runs in a sealed frame:
   its own empty origin, no network, no cookies, no storage, no sign-in. It is handed audio and hands back audio + numbers. */
const Split={
  MODEL:'https://huggingface.co/timcsy/demucs-web-onnx/resolve/main/htdemucs_embedded.onnx',SIZE:180534758,SHA:'',
  fr:null,port:null,wait:{},n:0,info:null,
  can(){return !IOS&&typeof WebAssembly==='object'&&'DecompressionStream' in window;},
  async model(onP){const c=await caches.open('bam-engine-1').catch(()=>null);const hit=c&&await c.match(this.MODEL);if(hit)return hit.arrayBuffer();
    if(navigator.storage&&navigator.storage.persist)navigator.storage.persist().catch(()=>{});
    const r=await fetch(this.MODEL,{credentials:'omit',referrerPolicy:'no-referrer'});if(!r.ok)throw new Error('The splitter download failed ('+r.status+')');
    const u=new Uint8Array(this.SIZE),rd=r.body.getReader();let o=0;for(;;){const {done,value}=await rd.read();if(done)break;if(o+value.length>u.length)throw new Error('The splitter file is not the one BAM expects');u.set(value,o);o+=value.length;onP&&onP(o/this.SIZE);}
    if(o!==this.SIZE)throw new Error('The splitter download stopped early. Try again.');
    const sha=[...new Uint8Array(await crypto.subtle.digest('SHA-256',u))].map(x=>x.toString(16).padStart(2,'0')).join('');this.sha=sha;
    if(this.SHA&&sha!==this.SHA)throw new Error('The splitter file is not the one BAM expects');
    if(c)await c.put(this.MODEL,new Response(u.slice())).catch(e=>console.warn('model not kept',e));return u.buffer;},
  async open(onP){if(this.port)return this.info;const text=n=>fetch(n).then(r=>{if(!r.ok)throw new Error('Missing '+n);return r.text();});
    const [wk,ort,mp3,notes,wasm]=await Promise.all([text('engine-worker.js'),text('engine-ort.js'),text('engine-mp3.js'),fetch('engine-notes.onnx').then(r=>r.arrayBuffer()),
      Promise.all([0,1].map(i=>fetch('engine-ort.wasm.gz.'+i).then(r=>{if(!r.ok)throw new Error('Missing engine file '+i);return r.blob();}))).then(b=>new Response(new Blob(b).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())]);
    const model=await this.model(onP);
    const fr=document.createElement('iframe');fr.setAttribute('sandbox','allow-scripts');fr.style.cssText='position:absolute;width:0;height:0;border:0;visibility:hidden';
    fr.srcdoc=`<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob:; worker-src blob:"><script>onmessage=e=>{onmessage=null;const w=new Worker(URL.createObjectURL(new Blob([e.data],{type:'text/javascript'})));w.onerror=x=>{parent.postMessage({bamEngine:x.message||'worker error'},'*')};w.postMessage(0,[e.ports[0]]);}<\/script>`;
    this.onErr=e=>{if(e.source===fr.contentWindow&&e.data&&e.data.bamEngine){const w=this.wait;this.wait={};for(const k in w)w[k].rej(new Error(e.data.bamEngine));}};addEventListener('message',this.onErr);
    await new Promise(r=>{fr.onload=r;document.body.appendChild(fr);});this.fr=fr;
    const ch=new MessageChannel();this.port=ch.port1;this.port.onmessage=e=>{const m=e.data;if(m.stage){this.onP&&this.onP(m.stage,m.p);return;}const w=this.wait[m.id];if(!w)return;delete this.wait[m.id];m.err?w.rej(new Error(m.err)):w.res(m.ok);};
    fr.contentWindow.postMessage(wk,'*',[ch.port2]);
    try{this.info=await this.ask({setup:{ort,mp3,notes,wasm,model,cpu:this.cpu}},[notes,wasm,model]);}catch(e){this.close();throw e;}
    return this.info;},
  ask(m,tr){return new Promise((res,rej)=>{m.id=++this.n;this.wait[m.id]={res,rej};this.port.postMessage(m,tr||[]);});},
  close(){if(this.onErr)removeEventListener('message',this.onErr);if(this.fr)this.fr.remove();const w=this.wait;this.fr=this.port=this.info=null;this.wait={};for(const k in w)w[k].rej(new Error('stopped'));},
  async run(blob,from,to){const buf=await blob.arrayBuffer();const oc=new OfflineAudioContext(2,1,44100);const ab=await oc.decodeAudioData(buf);
    const cut=c=>{const x=ab.getChannelData(Math.min(c,ab.numberOfChannels-1));return x.slice(from?Math.floor(from*44100):0,to?Math.floor(to*44100):x.length);};
    const L=cut(0),R=cut(1);return this.ask({split:[L,R],raw:this.raw},[L.buffer,R.buffer]);}
};

/* ---------------- lining notes up with what was heard ----------------
   heard: {vocals,bass,other:{n,note,onset}} 88 notes (A0 up) every 256/22050 s. hits: [[t,lane]] from the drums part. */
const Align=(()=>{
  const DT=256/22050,Q=4,ST=DT*Q;                                    // 46 ms grid for the path
  const GRP={vocals:'vocals',bass:'bass',guitar:'other',piano:'other',other:'other'};
  const lane=l=>l==='kick'?0:l==='snare'?1:2;
  const pitched=p=>p.type==='pitch'||p.type==='vocal';
  /* chroma (12) + note starts (12) per heard part, 3 drum rows; each block scaled to length 1 per step */
  function audioFeat(heard,hits,gs){const T=Math.max(1,...Object.values(heard).filter(Boolean).map(h=>Math.floor(h.n/Q)),...hits.length?[Math.ceil(hits[hits.length-1][0]/ST)+2]:[]);
    return gs.map(g=>{const D=g==='drums'?3:24,A=new Float32Array(T*D);
      if(g==='drums')for(const [t,l] of hits){const j=Math.round(t/ST);for(let d=-1;d<=1;d++)if(j+d>=0&&j+d<T)A[(j+d)*3+lane(l)]=Math.max(A[(j+d)*3+lane(l)],d?0.5:1);}
      else{const h=heard[g];for(let j=0;j<T;j++)for(let k=0;k<Q;k++){const f=j*Q+k;if(f>=h.n)break;for(let p=0;p<88;p++){const a=h.note[f*88+p],o=h.onset[f*88+p];if(a>50)A[j*D+(p+9)%12]+=a/255/Q;if(o>50)A[j*D+12+(p+9)%12]=Math.max(A[j*D+12+(p+9)%12],o/255*1.5);}}}
      return unit(A,T,D);});}
  function unit(A,T,D){const on=new Uint8Array(T);for(let j=0;j<T;j++){let s=0;for(let d=0;d<D;d++)s+=A[j*D+d]**2;if(s>0.01){on[j]=1;s=1/Math.sqrt(s);for(let d=0;d<D;d++)A[j*D+d]*=s;}else for(let d=0;d<D;d++)A[j*D+d]=0;}return {A,T,D,on};}
  function noteFeat(parts,gs,t0,t1,rot){const T=Math.ceil((t1-t0)/ST)+1;
    return gs.map(g=>{const D=g==='drums'?3:24,A=new Float32Array(T*D);
      for(const p of parts){if(g==='drums'){if(p.type==='drums')for(const n of p.notes){const j=Math.round((n[0]-t0)/ST);for(let d=-1;d<=1;d++)if(j+d>=0&&j+d<T)A[(j+d)*3+lane(n[1])]=Math.max(A[(j+d)*3+lane(n[1])],d?0.5:1);}continue;}
        if(!pitched(p)||GRP[p.role]!==g)continue;for(const n of p.notes){const c=(Math.round(n[2])+(rot||0)+120)%12,a=Math.round((n[0]-t0)/ST),b=Math.max(a+1,Math.round((n[0]+n[1]-t0)/ST));for(let j=Math.max(0,a);j<b&&j<T;j++)A[j*D+c]+=Math.max(0.35,1-(j-a)*0.05);if(a>=0&&a<T)A[a*D+12+c]=1.2;}}
      return unit(A,T,D);});}
  const W={vocals:1,bass:0.8,other:1,drums:0.8};
  function costRow(N,A,gs,i,out){const M=A[0].T;let w=0;out.fill(0);for(let g=0;g<gs.length;g++){const a=A[g],n=N[g],k=W[gs[g]],D=a.D;if(!n.on[i]){continue;}w+=k;const r=i*D;for(let j=0;j<M;j++){let s=0;const q=j*D;for(let d=0;d<D;d++)s+=n.A[r+d]*a.A[q+d];out[j]+=k*s;}}
    for(let j=0;j<M;j++)out[j]=w?1-out[j]/w:0.5;}
  /* cheapest path through the grid; the song may start before the notes and run past them. slope 1/2 to 2 */
  function path(N,A,gs){const n=N[0].T,M=A[0].T,bk=new Uint8Array(n*M);let p1=new Float32Array(M),p2=new Float32Array(M).fill(1e9),cur=new Float32Array(M),c=new Float32Array(M),c1=new Float32Array(M);
    costRow(N,A,gs,0,c);p1.set(c);for(let i=1;i<n;i++){c1.set(c);costRow(N,A,gs,i,c);const r=i*M;for(let j=0;j<M;j++){let b=1e9,w=0;
        if(j>0&&p1[j-1]<b){b=p1[j-1]+c[j];w=1;}if(j>1){const v=p1[j-2]+c[j]+0.12;if(v<b){b=v;w=2;}}if(j>0&&i>1){const v=p2[j-1]+c[j]+c1[j]+0.12;if(v<b){b=v;w=3;}}cur[j]=b;bk[r+j]=w;}
      const t=p2;p2=p1;p1=cur;cur=t;}
    let j=0;for(let k=1;k<M;k++)if(p1[k]<p1[j])j=k;const cost=p1[j]/n,out=new Int32Array(n).fill(-1);let i=n-1;out[i]=j;while(i>0){const w=bk[i*M+j];if(!w)break;if(w===1){i--;j--;}else if(w===2){i--;j-=2;}else{i-=2;j--;}out[i]=j;}
    for(let k=1;k<n;k++)if(out[k]<0)out[k]=out[k-1];return {out,cost};}
  /* how strongly the recording starts this note at time t (0..1) */
  function startAt(h,m,t,pad){const p=m-21;if(p<0||p>87)return 0;const f=Math.round(t/DT);let v=0;for(let k=-pad;k<=pad;k++){const q=f+k;if(q>=0&&q<h.n)v=Math.max(v,h.onset[q*88+p]);}return v/255;}
  /* is the note in the recording at all while it is held */
  function sounds(h,m,t,d){const p=m-21;if(p<0||p>87)return 0;const a=Math.max(0,Math.floor((t-0.06)/DT)),b=Math.min(h.n,Math.ceil((t+Math.min(0.6,Math.max(0.12,d)))/DT));let v=0;for(let q=a;q<b;q++)v=Math.max(v,h.note[q*88+p]);return v/255;}
  function pool(parts,heard){const o=[];for(const p of parts){if(!pitched(p))continue;const h=heard[GRP[p.role]];if(!h)continue;for(const n of p.notes)o.push([n[0],Math.round(n[2]),h]);}return o.sort((a,b)=>a[0]-b[0]);}
  const hitMap=hits=>{const m=[new Set(),new Set(),new Set()];for(const [t,l] of hits)for(let k=-3;k<=3;k++)m[lane(l)].add(Math.round(t/DT)+k);return m;};
  function score(parts,heard,hits,f,rot){let s=0,n=0;for(const [t,m,h] of pool(parts,heard)){s+=startAt(h,m+(rot||0),f(t),3);n++;}
    if(hits.length){const hm=hitMap(hits);for(const p of parts)if(p.type==='drums')for(const x of p.notes){s+=hm[lane(x[1])].has(Math.round(f(x[0])/DT))?0.6:0;n++;}}return n?s/n:0;}
  const interp=K=>t=>{let a=0,b=K.length-1;if(K.length<2)return t;if(t<=K[0][0])b=1;else if(t>=K[b][0])a=b-1;else while(b-a>1){const m=(a+b)>>1;if(K[m][0]<=t)a=m;else b=m;}const [x,y]=K[a],[u,v]=K[b];
    const sl=(t<K[0][0]||t>K[K.length-1][0])&&K.edge?K.edge:(v-y)/(u-x);return t<K[0][0]?K[0][1]+(t-K[0][0])*sl:t>K[K.length-1][0]?K[K.length-1][1]+(t-K[K.length-1][0])*sl:y+(t-x)*sl;};
  function fit(P){let n=P.length,a=0,b=0,c=0,d=0;for(const [x,y] of P){a+=x;b+=y;c+=x*x;d+=x*y;}const k=(n*d-a*b)/((n*c-a*a)||1);return [k,(b-k*a)/n];}
  /* parts in seconds (already through the song's own offset/stretch). -> {map, before, after, chance, rot, kind} or null */
  function run(parts,heard,hits){const use=parts.filter(p=>(pitched(p)&&heard[GRP[p.role]])||(p.type==='drums'&&hits.length));const all=use.flatMap(p=>p.notes.map(n=>n[0]));if(all.length<12)return null;
    const t0=Math.min(...all.slice(0,1),all.reduce((a,b)=>Math.min(a,b),1e9)),t1=use.reduce((a,p)=>p.notes.reduce((q,n)=>Math.max(q,n[0]+(p.type==='drums'?0.1:n[1])),a),0);
    const gs=['vocals','bass','other','drums'].filter(g=>use.some(p=>g==='drums'?p.type==='drums':pitched(p)&&GRP[p.role]===g));const id=t=>t;
    const H=Object.fromEntries(['vocals','bass','other'].map(k=>[k,heard[k]]));const before=score(use,H,hits,id);
    const A=audioFeat(H,hits,gs);let best=null;
    const tryRot=r=>{const q=path(noteFeat(use,gs,t0,t1,r),A,gs);q.rot=r;if(!best||q.cost<best.cost-(r?0.04:0))best=q;};tryRot(0);
    if(best.cost>0.45&&gs.some(g=>g!=='drums'))for(const r of [-1,1,-2,2,-3,3,-4,4,-5,5,6])tryRot(r);
    const pt=[];for(let i=0;i<best.out.length;i++)pt.push([t0+i*ST,best.out[i]*ST]);
    let K=[];for(let t=t0;t<=t1+1e-6;t+=Math.min(1.5,Math.max(0.5,(t1-t0)/8))){const L=pt.filter(q=>Math.abs(q[0]-t)<1.2);if(L.length<4)continue;const [k,b]=fit(L);K.push([t,k*t+b]);}
    if(K.length<2)return null;for(let i=1;i<K.length;i++)if(K[i][1]<=K[i-1][1]+0.05)K[i][1]=K[i-1][1]+0.05;
    const notes=pool(use,H),hm=hitMap(hits),dr=use.filter(p=>p.type==='drums').flatMap(p=>p.notes.map(n=>[n[0],lane(n[1])])).sort((a,b)=>a[0]-b[0]);
    /* nudge each stretch of the song to where its note starts really are */
    const tidy=(K,span,max)=>{const f=interp(K);const out=K.map(([x,y])=>{let bs=-1,bd=0;const N=notes.filter(n=>Math.abs(n[0]-x)<span),D=dr.filter(n=>Math.abs(n[0]-x)<span);if(N.length+D.length<4)return [x,y,0];
        for(let d=-max;d<=max+1e-9;d+=DT/2){let s=-Math.abs(d)*0.02*(N.length+D.length);for(const [t,m,h] of N)s+=startAt(h,m+best.rot,f(t)+d,1);for(const [t,l] of D)s+=hm[l].has(Math.round((f(t)+d)/DT))?0.5:0;if(s>bs){bs=s;bd=d;}}return [x,y+bd,1];});
      const med=out.map((k,i)=>{const a=out.slice(Math.max(0,i-1),i+2).map((q,z)=>q[1]-K[Math.max(0,i-1)+z][1]).sort((p,q)=>p-q);return [k[0],K[i][1]+a[a.length>>1]];});return med;};
    K=tidy(K,2.5,0.14);K=tidy(K,2,0.05);
    /* a straight line is best when it fits: it keeps the written rhythm exact */
    let [k,b]=fit(K),res=K.map(q=>Math.abs(k*q[0]+b-q[1])).sort((p,q)=>p-q);let kind='bends';let map=interp(Object.assign(K,{edge:k}));
    const line=t=>k*t+b;const sb=score(use,H,hits,map,best.rot),sl=score(use,H,hits,line,best.rot);if(sl>=sb*0.985||res[Math.floor(res.length*0.9)]<0.03){map=line;kind='line';}
    const after=Math.max(kind==='line'?sl:sb);let ch=0;for(const s of [-2.63,-1.37,1.19,2.41])ch+=score(use,H,hits,t=>map(t)+s,best.rot)/4;
    return {map,before,after,chance:ch,rot:best.rot,kind,k,b,cost:best.cost,
      good:after>ch*1.35+0.02,better:after>before*1.06+0.01};}
  /* Basic Pitch's own way of turning the 88-note picture into notes. -> [[t,d,midi,strength]] */
  function write(h,o){o=Object.assign({on:0.5,fr:0.3,min:11,lo:21,hi:108},o);const F=h.n,X=new Float32Array(F*88),O=new Float32Array(F*88);let mO=0,mD=0;const fd=new Float32Array(F*88);
    for(let i=0;i<F*88;i++){const p=i%88+21;if(p<o.lo||p>o.hi)continue;X[i]=h.note[i]/255;O[i]=h.onset[i]/255;if(O[i]>mO)mO=O[i];}
    for(let f=2;f<F;f++)for(let p=0;p<88;p++){const i=f*88+p,d=Math.max(0,Math.min(X[i]-X[i-88],X[i]-X[i-176]));fd[i]=d;if(d>mD)mD=d;}if(mD)for(let i=0;i<fd.length;i++)O[i]=Math.max(O[i],mO*fd[i]/mD);
    const E=X.slice(),out=[];const zero=(f,p)=>{E[f*88+p]=0;if(p<87)E[f*88+p+1]=0;if(p>0)E[f*88+p-1]=0;};
    for(let f=F-2;f>0;f--)for(let p=87;p>=0;p--){const i=f*88+p;if(O[i]<o.on||O[i]<=O[i-88]||O[i]<=O[i+88])continue;let q=f+1,k=0;while(q<F-1&&k<11){k=E[q*88+p]<o.fr?k+1:0;q++;}q-=k;if(q-f<=o.min)continue;
      let a=0;for(let g=f;g<q;g++){a+=X[g*88+p];zero(g,p);}out.push([+(f*DT).toFixed(3),+((q-f)*DT).toFixed(3),p+21,a/(q-f)]);}
    return out.sort((a,b)=>a[0]-b[0]||a[2]-b[2]);}
  return {run,write,sounds,startAt,score,DT,GRP,pitched};
})();

/* ---------------- the whole job for one saved song ---------------- */
const Engine={busy:false,q:[],cur:null,log:[],
  isFull:m=>(m.stems||[]).some(s=>s.role==='full'&&!s.off),isSplit:m=>(m.stems||[]).some(s=>s.split),
  /* notes that came from a game or score file are right; only their timing may need help */
  exact:m=>!!m.exact,
  card(){let c=$('splitCard');if(!c){c=document.createElement('div');c.id='splitCard';c.className='card';$('draft').after(c);}return c;},
  draw(){const c=this.card(),x=this.cur;if(!x&&!this.log.length){c.hidden=true;return;}c.hidden=false;
    c.innerHTML=(x?`<h3>Splitting “${esc(x.title)}”</h3><div class="note" id="spMsg">${esc(x.msg||'Starting…')}</div><div class="prog"><i id="spBar" style="width:${Math.round((x.p||0)*100)}%"></i></div>
      <div class="note" style="margin-top:8px">Keep this tab open.${this.q.length?' '+this.q.length+' more after this.':''}</div><div class="row" style="margin-top:10px"><button class="btn small" id="spStop">Stop</button></div>`:'')+
      this.log.map((l,i)=>`<div class="spl"><div class="t">${l.ok?'✓':'⚠'} ${esc(l.title)}</div>${l.lines.map(t=>`<div class="note">${esc(t)}</div>`).join('')}${l.ok?`<div class="row" style="margin-top:8px"><button class="btn small pri" data-sp="${esc(l.id)}">Practice</button><button class="btn small" data-un="${esc(l.id)}">Undo</button></div>`:''}</div>`).join('');
    const s=$('spStop');if(s)s.onclick=()=>{this.q=[];this.stopped=true;Split.close();};
    c.querySelectorAll('[data-sp]').forEach(b=>b.onclick=()=>{showTab('play');loadSong(b.dataset.sp);});
    c.querySelectorAll('[data-un]').forEach(b=>b.onclick=()=>this.undo(b.dataset.un));},
  say(msg,p){if(!this.cur)return;this.cur.msg=msg;this.cur.p=p;const a=$('spMsg'),b=$('spBar');if(a)a.textContent=msg;if(b)b.style.width=Math.round(p*100)+'%';},
  add(ids){if(!Split.can()){toast('Splitting needs a computer with Chrome. The split parts then show up on your phone.',6000);return;}
    for(const id of ids)if(!this.q.includes(id)&&!(this.cur&&this.cur.id===id))this.q.push(id);if(!this.busy)this.loop();else this.draw();},
  async loop(){this.busy=true;this.stopped=false;const keep=e=>{e.preventDefault();e.returnValue='';};addEventListener('beforeunload',keep);try{Wake.on();}catch(e){}
    while(this.q.length){const id=this.q.shift(),m=Store.song(id);if(!m)continue;this.cur={id,title:m.title};this.draw();
      try{const lines=await this.one(id);this.log.unshift({id,title:m.title,ok:true,lines});}
      catch(e){console.error('split failed',e);this.log.unshift({id,title:m.title,ok:false,lines:[this.stopped?'Stopped. Nothing changed.':'Nothing changed. '+(e.message||e)]});Split.close();}
      this.cur=null;this.draw();renderLib();}
    Split.close();this.busy=false;removeEventListener('beforeunload',keep);try{if(!Clock.playing)Wake.off();}catch(e){}},
  async one(id){const t0=performance.now();let meta=Store.song(id);const d=await getSongData(meta,m=>this.say(m,0.01));const src=d.stems.find(s=>s.role==='full'&&s.blob);if(!src)throw new Error('This song has no full recording on this computer.');if(d.missingNotes)throw new Error('This song’s notes aren’t on this computer yet. Open the song once, then try again.');
    this.say('Getting the splitter ready (first time: 180 MB)…',0.01);const info=await Split.open(p=>this.say('Downloading the splitter, one time only… '+Math.round(p*100)+'%',0.01+p*0.09));
    Split.onP=(s,p)=>this.say(s==='split'?'Splitting the song… '+Math.round(p*100)+'%'+(info.gpu?'':' (slow: this browser can’t use the graphics chip)'):s==='write'?'Saving the parts…':'Listening to each part…',s==='split'?0.1+p*0.65:0.75+p*0.15);
    this.say('Opening the recording…',0.1);const r=await Split.run(src.blob);if(this.stopped)throw new Error('stopped');
    const S=r.parts,top=Math.max(...Object.values(S).map(x=>x.rms)),there=k=>S[k].rms>Math.max(0.0015,top*0.02);
    const blob=k=>new Blob([S[k].mp3],{type:'audio/mpeg'});const heard={};for(const k of ['vocals','bass','other'])if(there(k))heard[k]=S[k].heard;
    this.say('Lining the notes up…',0.92);await new Promise(q=>setTimeout(q,30));const hits=there('drums')?await transcribeDrums(blob('drums')):[];
    const W=await this.notes(meta,d,heard,hits,there,blob);if(this.stopped)throw new Error('stopped');
    /* everything worked: only now touch the song */
    this.say('Saving…',0.97);meta=Store.song(id);if(!meta)throw new Error('The song was deleted.');
    const names={vocals:'Vocals',drums:'Drums',bass:'Bass',other:'Everything else'},add=[];
    for(const k of ['vocals','drums','bass','other']){if(!there(k))continue;const key='stem:'+id+':'+newId('');await DB.put('blobs',key,blob(k));add.push({name:names[k]+' (split).mp3',role:k,key,split:1});}
    await DB.put('songs',id+'~before',{parts:d.parts,beats:d.beats,sections:meta.sections||[],offset:meta.offset||0,stretch:meta.stretch||1,key:meta.key||'',bpm:meta.bpm||0,meta:(meta.parts||[])});
    meta.stems=(meta.stems||[]).filter(s=>!s.split).map(s=>s.role==='full'?{...s,off:1}:s).concat(add);
    if(W.changed){meta.sections=W.sections;meta.offset=W.offset;meta.stretch=W.stretch;meta.parts=W.parts.map(p=>({id:p.id,role:p.role,type:p.type,label:p.label,count:p.notes.length}));if(!meta.key)meta.key=keyFromParts(W.parts)||'';
      delete meta.inline;await DB.put('songs',id,{parts:W.parts,beats:W.beats});delete meta.cloudNotes;}
    if(meta.conv)meta.conv='1:'+meta.stems.length;meta.updatedAt=Date.now();Store.saveSong(meta);Cloud.syncUp();
    if(P.meta&&P.meta.id===id)loadSong(id);this.last={r:{secs:r.secs},info,total:(performance.now()-t0)/1000,W};
    return [`${add.map(s=>({vocals:'vocals',drums:'drums',bass:'bass',other:'everything else'})[s.role]).join(', ').replace(/^./,c=>c.toUpperCase())} can now be turned off one by one.`,...W.lines];},
  /* line up, clean, and fill in the notes. Returns new data, changes nothing itself */
  async notes(meta,d,heard,hits,there,blob){const off=meta.offset||0,st=meta.stretch||1,f0=t=>t*st+off;
    let parts=d.parts.map(p=>({...p,notes:p.notes.map(n=>{const q=n.slice();q[0]=f0(n[0]);if(p.type!=='drums')q[1]=n[1]*st;return q;})}));
    let beats=d.beats.map(b=>[f0(b[0]),...b.slice(1)]),sections=(meta.sections||[]).map(s=>({...s,start:f0(s.start),end:f0(s.end)}));const lines=[];let changed=false;
    if(parts.length){const a=Align.run(parts,heard,hits);this.align=a&&{...a,map:null};
      if(!a)lines.push('Too few notes to line up.');
      else if(!a.good)lines.push('BAM couldn’t match these notes to this recording, so their timing was left alone. They may be from a different version of the song.');
      else{if(a.rot)lines.push(`The notes are written ${Math.abs(a.rot)} half step${Math.abs(a.rot)>1?'s':''} ${a.rot>0?'lower':'higher'} than the recording.`);
        if(a.better){const sh=sections.length?a.map(sections[0].start)-sections[0].start:a.map(0);const mv=t=>Math.max(0,+a.map(t).toFixed(3));
          for(const p of parts)for(const n of p.notes){const e=n[0]+(p.type==='drums'?0:n[1]),s=mv(n[0]);if(p.type!=='drums')n[1]=+Math.max(0.05,a.map(e)-s).toFixed(3);n[0]=s;}
          beats=beats.map(b=>[mv(b[0]),...b.slice(1)]);sections=sections.map(s=>({...s,start:mv(s.start),end:mv(s.end)}));changed=true;
          lines.push(a.kind==='line'?'Notes lined up with the recording.':'Notes lined up with the recording, following its tempo changes.');}
        else lines.push('The notes were already lined up.');}
      const fits=!a||a.good;
      if(!meta.exact&&fits){const solo=parts.filter(p=>Align.pitched(p)&&Align.GRP[p.role]==='other').length===1;
        for(const p of parts.slice()){if(!Align.pitched(p)||p.notes.length<8)continue;const h=heard[Align.GRP[p.role]];if(!h)continue;const nm=ROLE_LABEL[p.role].toLowerCase();
          const ok=n=>Align.sounds(h,Math.round(n[2]),n[0],n[1])>=0.25,keep=p.notes.filter(ok),sh=keep.length/p.notes.length;
          if(sh<0.6&&p.role!=='vocals'&&(p.role==='bass'||solo)){const nw=this.write(h,p.role);if(nw.length>=20){p.notes=nw;p.label=ROLE_LABEL[p.role]+' (from the split part)';changed=true;lines.push(`Only ${Math.round(sh*100)}% of the ${nm} notes were in the recording, so BAM wrote that part again by listening.`);continue;}}
          const gone=p.notes.length-keep.length;if(gone&&sh>=0.6&&p.role!=='vocals'){p.notes=keep;changed=true;lines.push(`Removed ${gone} ${nm} note${gone>1?'s':''} the recording doesn’t have.`);}}}}
    const has=r=>parts.some(p=>p.role===r);
    if(!meta.exact||!parts.length){
      if(!has('vocals')&&heard.vocals){const ns=await transcribeMono(blob('vocals'),70,1100);if(ns.length>=20){parts.push({role:'vocals',type:'vocal',label:'Vocals (from the split part)',notes:ns.map(n=>[n[0],n[1],n[2],''])});lines.push('Wrote the vocal melody.');changed=true;}}
      if(!has('bass')&&heard.bass){const ns=this.write(heard.bass,'bass');if(ns.length>=20){parts.push({role:'bass',type:'pitch',label:'Bass (from the split part)',notes:ns});lines.push('Wrote the bass line.');changed=true;}}
      if(!has('drums')&&hits.length>=20){parts.push({role:'drums',type:'drums',label:'Drums (from the split part)',notes:hits});lines.push('Wrote the drums.');changed=true;}
      if(!has('piano')&&!has('guitar')&&!has('other')&&heard.other){const ns=this.write(heard.other,'piano');if(ns.length>=20){parts.push({role:'piano',type:'pitch',label:'Chords and melody (from the split part)',notes:ns});lines.push('Wrote the chords and melody as piano notes.');changed=true;}}}
    if(changed)parts=finalizeParts(parts);
    return {parts,beats,sections,offset:0,stretch:1,lines,changed};},
  write(h,role){const R={bass:[28,60,0.45,0.3],guitar:[40,84,0.5,0.3],piano:[33,96,0.5,0.3]}[role]||[28,96,0.5,0.3];let ns=Align.write(h,{lo:R[0],hi:R[1],on:R[2],fr:R[3]});
    if(role==='bass'){const o=[];for(const n of ns){const l=o[o.length-1];if(l&&n[0]<l[0]+0.06){if(n[3]>l[3])o[o.length-1]=n;continue;}if(l&&l[0]+l[1]>n[0])l[1]=+(n[0]-l[0]).toFixed(3);o.push(n);}ns=o;}
    else{const o=[];for(let i=0;i<ns.length;){let j=i;while(j<ns.length&&ns[j][0]-ns[i][0]<0.045)j++;const t=ns[i][0];o.push(...ns.slice(i,j).sort((a,b)=>b[3]-a[3]).slice(0,role==='guitar'?6:8).map(n=>[t,n[1],n[2],n[3]]));i=j;}ns=o;}
    return ns.map(n=>[n[0],n[1],n[2],null]);},
  async undo(id){const m=Store.song(id);if(!m)return;const b=await DB.get('songs',id+'~before').catch(()=>null);if(!b){toast('Undo works on the computer that split the song',4000);return;}
    const gone=(m.stems||[]).filter(s=>s.split);m.stems=(m.stems||[]).filter(s=>!s.split).map(s=>{const q={...s};delete q.off;return q;});
    m.sections=b.sections;m.offset=b.offset;m.stretch=b.stretch;m.key=b.key;m.bpm=b.bpm;m.parts=b.meta;delete m.inline;delete m.cloudNotes;if(m.conv)m.conv='1:'+m.stems.length;
    await DB.put('songs',id,{parts:b.parts,beats:b.beats});m.updatedAt=Date.now();Store.saveSong(m);for(const s of gone){DB.del('blobs',s.key).catch(()=>{});if(s.cloud)Cloud.del(s.key,s.cloud);}DB.del('songs',id+'~before').catch(()=>{});
    Cloud.syncUp();this.log=this.log.filter(l=>l.id!==id);this.draw();renderLib();if(P.meta&&P.meta.id===id)loadSong(id);toast('Back to how it was');}
};
