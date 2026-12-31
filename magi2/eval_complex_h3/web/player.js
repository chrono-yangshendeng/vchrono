const movies=[$("va"),$("vb")], selectors=[$("modelA"),$("modelB")];
const panelKeys=new Set(fresh.filter(p=>p.purposes.some(k=>k==="panel"||k==="deep")).map(p=>p.id));
const nativeKeys=new Set(fresh.filter(p=>p.target===720).map(p=>p.id));
const viewer={playing:false,audio:-1,blind:false,sides:["M","H4"],loaded:false,epoch:0,raf:0,votes:[]};
const duration=()=>+$("clipLen").value;
const scene=()=>$("scene").value;
const cueInfo=()=>D.goals.find(g=>g.scene===scene());
const dims=["运镜稳定","主体与物理","画面细节","指令遵循","声音与同步"];
function pause(){
  cancelAnimationFrame(viewer.raf);
  viewer.playing=false;
  movies.forEach(m=>m.pause());
  $("play").textContent="播放";
}
function clock(t){
  $("seek").value=t;
  $("stamp").textContent=num(t)+" / "+duration()+"s";
}
function sync(t){
  const pos=Math.max(0,Math.min(duration(),t));
  movies.forEach(m=>{if(m.readyState>=1)m.currentTime=Math.min(pos,m.duration);});
  clock(pos);
}
function tick(){
  if(!viewer.playing)return;
  const master=movies[viewer.audio===1?1:0],slave=movies[viewer.audio===1?0:1];
  if(master.ended||slave.ended||master.currentTime>=duration()){
    pause();sync(duration());return;
  }
  if(Math.abs(master.currentTime-slave.currentTime)>.06 && !slave.seeking)slave.currentTime=master.currentTime;
  clock(master.currentTime);
  viewer.raf=requestAnimationFrame(tick);
}
async function play(){
  if(viewer.playing){pause();return;}
  if($("play").disabled)return;
  const session=viewer.epoch;
  if(+($("seek").value)>=duration()-.02)sync(0);
  try{
    await Promise.all(movies.map(m=>m.play()));
    if(session!==viewer.epoch)return;
    viewer.playing=true;
    $("play").textContent="暂停";
    tick();
  }catch(e){
    if(session===viewer.epoch)problem("无法播放。请检查 H.264 / AAC 支持和媒体文件，然后重新选择场景。");
  }
}
function audio(side){
  viewer.audio=side;
  movies.forEach((m,k)=>m.muted=k!==side);
  document.querySelectorAll("[data-audio]").forEach(b=>b.setAttribute("aria-pressed",+b.dataset.audio===side));
  $("mute").setAttribute("aria-pressed",side===-1);
}
function problem(msg){
  pause();
  $("mediaError").hidden=false;
  $("mediaError").textContent=msg;
}
function sceneOptions(prefer){
  $("longClip").disabled=!$("original").checked;
  if($("longClip").disabled&&duration()===15)$("clipLen").value="10";
  const t=duration();
  const scenes=D.goals.filter(g=>t===5||(t===10?D.deep.includes(g.scene):nativeKeys.has(keyOf("M",g.scene,t))));
  opts($("scene"),scenes.map(g=>[g.scene,`${g.scene} · ${g.title}`]));
  if(scenes.some(g=>g.scene===prefer))$("scene").value=prefer;
}
function modelOptions(s,t,keys){
  const displayOrder=[...groups,"MF","HF","H1","H2","MN","MS","MD2","MD4","MD3S4","MD3S6"];
  const available=displayOrder.filter(g=>keys.has(keyOf(g,s,t)));
  selectors.forEach((el,k)=>{
    const value=el.value;
    opts(el,available.map(g=>[g,labels[g]]));
    el.value=available.includes(value)?value:available[k];
  });
}
function mediaUrl(key){
  if($("original").checked)return `native/${key}.mp4`;
  const embedded=$("clip-"+key);
  if(!embedded)return `clips/${key}.mp4`;
  const bytes=Uint8Array.from(atob(embedded.textContent),s=>s.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes],{type:"video/mp4"}));
}
function showPair(reset=true){
  const t=duration(), pos=reset?0:Math.min(t,+$("seek").value), s=scene(), epoch=++viewer.epoch;
  const keys=$("original").checked?nativeKeys:panelKeys;
  pause();
  viewer.loaded=true;
  $("goal").textContent=cueInfo().inspect;
  $("mediaError").hidden=true;
  $("seek").max=t;
  clock(pos);
  if(viewer.blind){
    viewer.sides=$("pair").value.split(",");
    if(crypto.getRandomValues(new Uint8Array(1))[0]<128)viewer.sides.reverse();
    document.querySelectorAll("#voteRows select").forEach(el=>el.value="");
    $("vote").disabled=true;
    audio(-1);
  }else{
    modelOptions(s,t,keys);
    viewer.sides=selectors.map(n=>n.value);
  }
  const stems=viewer.sides.map(g=>keyOf(g,s,t));
  $("play").disabled=true;
  $("play").textContent="加载中";
  const ready=new Set();
  movies.forEach((m,k)=>{
    if(m.src.startsWith("blob:"))URL.revokeObjectURL(m.src);
    m.onloadedmetadata=()=>{
      if(epoch!==viewer.epoch)return;
      ready.add(k);
      m.playbackRate=+$("speed").value;
      if(ready.size===2){sync(pos);$("play").disabled=false;$("play").textContent="播放";}
    };
    m.onerror=()=>{
      if(epoch!==viewer.epoch)return;
      $("play").textContent="不可用";
      $("play").disabled=true;
      problem($("original").checked?"未找到本地原片或格式不支持。可关闭「本地原片」使用内嵌预览。":"媒体不可用。请确认下载了完整 HTML 文件，且浏览器支持 H.264 / AAC。");
    };
    if(keys.has(stems[k]))m.src=mediaUrl(stems[k]);
    else {m.removeAttribute("src");$("play").textContent="不可用";problem("所选版本尚无已校验样片，请切换场景或配置。");}
    m.load();
  });
  const cues=cueInfo().events.map(e=>[e.s*t/5,e.sound]);
  $("cues").innerHTML="跳至目标 "+cues.map(([at,title])=>`<button title="${esc(title)}" data-at="${at}">${num(at,1)}s</button>`).join("");
  $("cues").querySelectorAll("button").forEach(b=>b.onclick=()=>{pause();sync(+b.dataset.at);});
  if(!viewer.blind)observations(stems);
}
function visibleNote(s,t,g){
  return D.analysis.findings?.corrections?.[`${s}_${t}s`]?.[g]||grade(s,t)?.ratings[g]?.note||"附加实测，未参与遮标打分。";
}
function observations(stems){
  const s=scene(), t=duration(), panel=grade(s,t);
  const insight=D.analysis.findings?.scenes?.[`${s}_${t}s`];
  let text="";
  for(const [i,g] of viewer.sides.entries()){
    const q=D.quality[stems[i]];
    text+=`<h3>${"AB"[i]} · ${label(g)}</h3><p>${esc(visibleNote(s,t,g))}</p>`;
    if(q)text+=`<p class="meta">光流 ${num(q.video.mean_flow_px_s,1)} px/s · 闪烁代理 ${num(q.video.flicker_pct,1)}% · RMS ${num(q.audio.rms_dbfs,1)} dBFS</p>`;
    const r=q?.relative;
    if(r)text+=`<p class="meta">相对自身 BF16　PSNR ${num(r.psnr_db)} dB · SSIM ${num(r.ssim,3)} · STFT ${similarity(r.stft_cos,D.gate.review_if.stft_cos_below)}</p>`;
    const face=D.analysis.landmarks?.[stems[i]];
    if(face?.end_over_start)text+=`<p>头部高度末段 / 开头 ${num(face.end_over_start)}×（目标 1×）。两端各取 0.6 秒，姿态也会影响估算。</p>`;
    if(q?.video.first_ssim!=null)text+=`<p>相对同一输入的首帧 SSIM：${num(q.video.first_ssim,4)}</p>`;
    if(s==="P08"&&D.analysis.diagnostics){
      const peaks=D.analysis.diagnostics.piano[g].beats.map(b=>b.peaks_hz_db[0]?.[0]??"—");
      text+=`<p>四个目标拍点后 20–380 ms 的最强谱峰：${peaks.join(" / ")} Hz。可能是泛音，不等于基频。</p>`;
    }
  }
  text+=`<p class="fine">${link(`prompts/${s}_${t}s.magi.md`,"MAGI-2 提示词")}　${link(`prompts/${s}_${t}s.h3.txt`,"H3 提示词")}`;
  if(cueInfo().first_frame)text+=`　${link(cueInfo().first_frame,"输入首帧")}`;
  const mediaBase=$("original").checked?"":"https://raw.githubusercontent.com/chrono-yangshendeng/vchrono/main/magi2/eval_complex_h3/";
  if(t===10&&D.grids.includes(s))text+=`　${link(`${mediaBase}grids/${s}_10s.mp4`,"四宫格 · 四音轨 ↗")}`;
  if(t===10&&D.sheets.includes(s))text+=`　${link(`${mediaBase}sheets/${s}_10s.png`,"原尺寸接触表 ↗")}`;
  $("sceneNotes").innerHTML=text+"</p>";
  const rows=stems.flatMap((key,k)=>(D.quality[key]?.cue_candidates||[]).map(event=>[
    "AB"[k],num(event.target_s),num(event.sound_s),num(event.motion_s),num(event.audio_minus_motion_ms,0)]));
  const words=stems.map((key,k)=>{
    const asr=D.analysis.speech?.results[key];
    if(!asr)return "";
    const spans=(asr.activity_s||[]).map(([a,b])=>`${num(a)}–${num(b)}`).join("、");
    return `<p>${"AB"[k]} · ASR：${esc(asr.text||"未识别")}<br>语音分段后：${esc(asr.vad_text||"未识别")}</p><p class="fine">候选语音区间（秒）：${spans||"未检测到"}</p>`;
  }).join("");
  $("soundNotes").innerHTML=`${insight?`<p>${esc(insight)}</p>`:""}<div class="scroll">${table(["片","目标 s","声峰 s","动峰 s","声−动 ms"],rows)}</div>${words}<p class="fine">在目标 ±250 ms 内独立找最近的显著声学起音和帧差变化，缺峰留空。峰值可能来自背景，不能据此断言口型偏移。ASR 只作核对。</p>`;
  $("panelVerdicts").hidden=!panel;
  if(!panel)return;
  $("wtl").textContent=`MAGI-2 BF16 对 H3 BF16　${wtl(totals(t,"bf16"))}`;
  const notes=D.goals.filter(g=>grade(g.scene,t)).map(g=>{
    const row=grade(g.scene,t);
    return [`<button data-jump="${g.scene}">${g.scene} · ${g.title}</button>`,outcome[row.comparisons.bf16.outcome],
      outcome[row.comparisons.fast.outcome],prose(visibleNote(g.scene,t,"M")),prose(visibleNote(g.scene,t,"H4"))];
  });
  const results=D.analysis.ratings, pairs=results?.totals[t];
  const axes=pairs?Object.entries(pairs).map(([name,item])=>{
    const [a,b]=results.pairs[name];
    const score=r=>`${r.W} / ${r.T} / ${r.L}`;
    return [label(a)+" vs "+label(b),score(item.overall),...item.axes.map(score)];
  }):[];
  const stats=D.analysis.summary.panels[t], filtered=stats.without_disputed_panels;
  const exclude=stats.excluded_on_reinspection.map(k=>k.split("_")[0]).join("、");
  $("judgments").innerHTML=table(["左项相对右项 · 胜 / 平 / 负","总分",...(results?.axes||[])],axes)+
    `<p class="fine">单一 AI 评审对重排遮标关键帧按运镜、主体物理、细节、指令各评 1–5 分，总差小于 2 为平。评审见过预实验，可能识别风格；不是多人双盲。音频另列。</p>
    <p>保留初评，不事后改分。${t===5?"P09 放大后确认 Mixed 仍有钥匙。":"P10 放大后确认 H3 两人未融合，问题是发言和动作轮次偏晚。"} 剔除 ${exclude} 后，BF16 为 ${wtl(filtered.bf16)}，加速档为 ${wtl(filtered.fast)}。${link("recheck.webp","查看分隔放大图 ↗")}</p>
    <h3>MAGI-2 相对 H3 · ${t} 秒</h3>`+table(["场景","BF16","加速","MAGI-2 BF16","H3 BF16"],notes);
  $("judgments").querySelectorAll("[data-jump]").forEach(b=>b.onclick=()=>{
    $("scene").value=b.dataset.jump;showPair();$("scene").focus();window.scrollTo(0,0);
  });
}
function next(){
  const el=$("scene");el.selectedIndex=(el.selectedIndex+1)%el.options.length;
  showPair();
}
function toggleBlind(){
  viewer.blind=!viewer.blind;
  const hidden=viewer.blind;
  $("blind").setAttribute("aria-pressed",hidden);
  $("blind").textContent=hidden?"结束遮标评审":"开始遮标评审";
  $("pairField").hidden=$("voteBox").hidden=!hidden;
  $("unmasked").hidden=$("originalField").hidden=hidden;
  $("original").checked=false;
  sceneOptions(scene());
  selectors.forEach(el=>el.hidden=hidden);
  $("exportVotes").hidden=hidden||!viewer.votes.length;
  if(!hidden){
    const summary={};
    for(const v of viewer.votes){
      const key=`${label(v.pair[0])} / ${label(v.pair[1])} · ${v.seconds}s`;
      summary[key]??={W:0,T:0,L:0};
      summary[key][v.outcome]++;
    }
    $("localVotes").textContent=Object.entries(summary).map(([k,o])=>`${k}：${wtl(o)}`).join("　");
  }
  $("localVotes").hidden=hidden||!viewer.votes.length;
  showPair();
}
function bindPlayer(){
  sceneOptions("P02");
  selectors.forEach((el,k)=>{
    opts(el,groups.map(g=>[g,labels[g]]));el.value=viewer.sides[k];el.onchange=()=>showPair(false);
  });
  $("scene").onchange=$("pair").onchange=()=>showPair();
  $("nextScene").onclick=next;
  $("clipLen").onchange=()=>{sceneOptions(scene());showPair();};
  $("original").onchange=()=>{sceneOptions(scene());showPair(false);};
  $("speed").onchange=()=>movies.forEach(m=>m.playbackRate=+$("speed").value);
  $("play").onclick=play;
  $("restart").onclick=()=>{pause();sync(0);};
  $("seek").oninput=e=>sync(+e.target.value);
  $("mute").onclick=()=>audio(-1);
  document.querySelectorAll("[data-audio]").forEach(b=>b.onclick=()=>audio(+b.dataset.audio));
  $("blind").onclick=toggleBlind;
  $("voteBox").insertAdjacentHTML("afterend",`<p class="meta" id="localVotes" hidden></p>`);
  $("voteRows").innerHTML=dims.map(d=>`<label>${d}<select><option value="">请选择</option><option value="A">A</option><option value="T">相当</option><option value="B">B</option></select></label>`).join("");
  const picks=[...$("voteRows").querySelectorAll("select")];
  $("voteRows").onchange=()=>{$("vote").disabled=$("play").disabled||!picks.every(el=>el.value);};
  $("vote").onclick=()=>{
    const pair=$("pair").value.split(","), votes=picks.map(el=>el.value), sides=[...viewer.sides];
    const balance=votes.reduce((score,v)=>score+(v==="T"?0:(sides[v==="A"?0:1]===pair[0]?1:-1)),0);
    viewer.votes.push({scene:scene(),seconds:duration(),sides,pair,dimensions:dims,votes,outcome:balance===0?"T":balance>0?"W":"L"});
    $("voteCount").textContent=`本页已记 ${viewer.votes.length} 票，结束遮标后可导出。刷新即清除。`;
    next();
  };
  $("exportVotes").onclick=()=>{
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([JSON.stringify(viewer.votes,null,2)],{type:"application/json"}));
    a.download="review-votes.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  };
}
