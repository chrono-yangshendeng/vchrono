let videos=[], urls=[], sound=-1, playing=false, blind=false, duration=5, generation=0, frameLoop;
const pack=k=>D.media.find(m=>`${m.scene}_${m.seconds}`===k);
const caseKey=(g,m)=>`${g.split("_")[0]}_${m.scene}_${m.seconds}s_720${g.endsWith("_repeat")?"_repeat":""}`;
function mediaURL(name){
  const raw=atob(A.video[name]);
  const blob=new Blob([Uint8Array.from(raw,c=>c.charCodeAt(0))],{type:"video/mp4"});
  const url=URL.createObjectURL(blob);urls.push(url);
  return url;
}
function seekTime(t,except=-1){
  t=Math.max(0,Math.min(t,duration-.04));
  videos.forEach((v,i)=>{if(i!==except&&v.readyState)v.currentTime=t;});
  $("seek").value=t;
  $("time").textContent=fmt(t)+"s";
}
function pause(){
  playing=false;cancelAnimationFrame(frameLoop);
  videos.forEach(v=>v.pause());
  $("play").textContent="播放";
}
function stopAndClear(){
  pause();
  videos.forEach(v=>{v.removeAttribute("src");v.load();});
  urls.forEach(url=>URL.revokeObjectURL(url));
  urls=[];videos=[];
}
function sync(){
  if(!playing)return;
  const t=videos[0].currentTime;
  if(t>=duration-.018||videos.some(v=>v.ended)){
    pause();seekTime(duration-.04);return;
  }
  videos.slice(1).forEach(v=>{
    if(!v.seeking&&Math.abs(v.currentTime-t)>.06)v.currentTime=t;
  });
  $("seek").value=t;$("time").textContent=fmt(t)+"s";
  frameLoop=requestAnimationFrame(sync);
}
async function play(){
  if(playing){pause();return;}
  if(!videos.length||$("play").disabled)return;
  if(videos[0].currentTime>=duration-.06)seekTime(0);
  const token=generation;
  try {
    playing=true;$("play").textContent="暂停";
    await Promise.all(videos.map(v=>v.play()));
    if(token===generation&&playing)sync();
  }catch(e){
    if(token===generation&&playing){pause();$("playInfo").textContent="无法播放。请使用支持 H.264/AAC 的浏览器打开本地 HTML。";}
  }
}
function chooseSound(index){
  sound=index;
  videos.forEach((v,i)=>{
    const on=i===sound;
    v.muted=!on;
    const tile=v.closest(".tile");
    tile.toggleAttribute("data-speaking",on);
    const b=tile.querySelector("button");
    b.setAttribute("aria-pressed",on);
    b.textContent=on?"静音":"听这轨";
  });
}
function shuffle(items){
  const a=items.slice();
  for(let i=a.length-1;i>0;i--){
    const j=Math.floor(Math.random()*(i+1));
    [a[i],a[j]]=[a[j],a[i]];
  }
  return a;
}
function panel(order=null,position=0){
  const token=++generation;
  stopAndClear();
  const m=pack($("case").value);
  if(!m)return;
  const preset=$("quad");
  const prior=preset.value;
  preset.innerHTML=opts(m.quads.map((q,i)=>[i,q.title]))+'<option value="manual" disabled>自选组合</option>';
  preset.value=order?"manual":m.quads[prior]?prior:"0";
  const groups=order||m.quads[preset.value]?.order||m.rows.slice(0,4);
  preset.disabled=blind;
  duration=m.seconds;$("seek").max=duration-.04;
  $("reveal").hidden=blind;
  $("play").disabled=true;$("time").textContent=fmt(position)+"s";$("seek").value=position;
  $("blind").textContent=blind?"显示对应配置":"遮标重排";
  $("viewer").innerHTML=groups.map((g,i)=>`<div class="tile">
    <div class="tileHead"><strong>${"ABCD"[i]}</strong>
      <select aria-label="画面 ${"ABCD"[i]} 的推理配置" ${blind?"hidden":""}>${opts(m.rows.map(k=>[k,labels(k)]))}</select>
      <button aria-label="切换至音轨 ${i+1}">听这轨</button></div>
    <video playsinline muted preload="auto" aria-label="配对片段 ${"ABCD"[i]}"></video>
    </div>`).join("");
  $("playInfo").textContent="正在读入本地预览…";
  videos=[...$("viewer").querySelectorAll("video")];
  videos.forEach((v,i)=>{
    const tile=v.closest(".tile"), sel=tile.querySelector("select");
    sel.value=groups[i];
    sel.onchange=()=>{
      const next=groups.slice();
      const match=next.indexOf(sel.value);
      if(match>=0)next[match]=next[i];
      next[i]=sel.value;
      preset.value="manual";
      panel(next,Number($("seek").value));
    };
    tile.querySelector("button").onclick=()=>chooseSound(sound===i?-1:i);
    v.onclick=play;v.playbackRate=Number($("rate").value);
    v.onloadeddata=()=>{
      if(generation!==token)return;
      if(videos.every(x=>x.readyState>=2)){
        seekTime(position);
        $("play").disabled=false;
        $("playInfo").textContent="内嵌 512×288 预览 · 仅播放选中音轨。数字键 1–4 切音，空格播放，← → 逐帧。预览不参与评分。";
      }
    };
    v.onerror=()=>{if(generation===token)$("playInfo").textContent="解码失败，请检查浏览器的 H.264/AAC 支持。";};
    v.src=mediaURL(caseKey(groups[i],m));v.load();
  });
  chooseSound(-1);
  $("cue").innerHTML=m.keyframes.map(f=>`<button data-t="${f/25}">f${f} · ${fmt(f/25)}s</button>`).join("");
  const slug=$("case").value;
  const note=m.seconds===15?D.copy.long_comparison:D.copy.observations[slug];
  $("observations").innerHTML=narrative([[clipLabel(m.scene,m.seconds),note]]);
  $("sheet").innerHTML=figure(slug,"六档关键帧接触表 · "+m.sheet_rows.map(labels).join("、"));
  const input=D.config.prompts[`${m.scene}_${m.seconds}`];
  $("prompt").textContent=input.prompt+"\n\n输入 SHA-256: "+input.sha256+"\n"+
    m.rows.map(k=>`${labels(k)}: ${D.raw[caseKey(k,m)].streams.sha256}`).join("\n");
}
function setupViewer(){
  $("case").innerHTML=opts(D.media.map(m=>[`${m.scene}_${m.seconds}`,clipLabel(m.scene,m.seconds)+(m.seconds===15?" · 另测":"")]));
  if(pack("P02_10"))$("case").value="P02_10";
  $("case").onchange=()=>{blind=false;$("quad").value="0";panel();};
  $("quad").onchange=()=>panel(null,Number($("seek").value));
  $("blind").onclick=()=>{
    if(blind){
      blind=false;
      $("quad").disabled=false;
      [...$("viewer").querySelectorAll("select")].forEach(el=>el.hidden=false);
      $("blind").textContent="遮标重排";$("reveal").hidden=false;
    }else{
      blind=true;
      panel(shuffle([...$("viewer").querySelectorAll("select")].map(el=>el.value)),0);
    }
  };
  $("play").onclick=play;
  $("seek").oninput=()=>{pause();seekTime(Number($("seek").value));};
  $("back").onclick=()=>{pause();seekTime(Number($("seek").value)-.04);};
  $("next").onclick=()=>{pause();seekTime(Number($("seek").value)+.04);};
  $("rate").onchange=()=>videos.forEach(v=>v.playbackRate=Number($("rate").value));
  $("cue").onclick=e=>{const b=e.target.closest("[data-t]");if(b){pause();seekTime(Number(b.dataset.t));}};
  document.addEventListener("keydown",e=>{
    if($("watch").hidden||$("lightbox").open||/BUTTON|SELECT|INPUT|SUMMARY/.test(e.target.tagName))return;
    if(e.code==="Space"){e.preventDefault();play();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();$(e.key==="ArrowLeft"?"back":"next").click();}
    if(/^[1234]$/.test(e.key)&&Number(e.key)<=videos.length)chooseSound(Number(e.key)-1);
  });
}
function route(){
  const id=["speed","ablation","quality","watch","audit"].includes(location.hash.slice(1))?location.hash.slice(1):"speed";
  document.querySelectorAll("main>section").forEach(s=>s.hidden=s.id!==id);
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+id)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  });
  if(id==="watch"){if(!videos.length)panel();}else pause();
  if(id==="speed")refresh();
  window.scrollTo(0,0);
}
function start(){
  headline();setupViewer();quality();ablation();audit();
  $("decisions").innerHTML=narrative(D.copy.decisions||[]);
  $("scalePrint").innerHTML=figure("scaling","完整时长扩展与外部对照");
  $("perfPrints").innerHTML=figure("efficiency_5s","5 秒 · 每卡效率与成本前沿")+figure("efficiency","10 秒 · 每卡效率与成本前沿");
  $("sets").onclick=e=>{if(e.target.dataset.set)setPreset(e.target.dataset.set);};
  $("legend").onchange=e=>{const i=e.target; i.checked?active.add(i.value):active.delete(i.value);preset=null;refresh();};
  ["log","metric","window","sec","heat"].forEach(k=>$(k).onchange=()=>{
    if(k==="window"){
      const lengths=durations();
      for(const o of $("sec").options)o.hidden=o.disabled=!lengths.includes(Number(o.value));
      if(!lengths.includes(Number($("sec").value)))$("sec").value="10";
      $("sec").disabled=lengths.length===1;
    }
    if(k==="heat"&&preset)setPreset(preset);
    else refresh(k==="heat"||k==="window");
  });
  $("price").oninput=()=>refresh();
  $("price").onblur=()=>{$("price").value=fmt(price());};
  $("csv").onclick=()=>download("measurements.csv",D.csv,"text/csv;charset=utf-8");
  $("qcsv").onclick=()=>download("quality.csv",D.qcsv,"text/csv;charset=utf-8");
  $("json").onclick=()=>download("measurements.json",json(D.raw),"application/json");
  document.addEventListener("click",e=>{
    const b=e.target.closest("button");if(!b)return;
    if(b.dataset.view){
      $("case").value=b.dataset.view;blind=false;panel();location.hash="watch";
    }else if(b.dataset.record){
      inspect(b.dataset.record);
      if(location.hash!=="#audit")location.hash="audit";
      setTimeout(()=>$("raw").parentElement.scrollIntoView({block:"center"}),80);
    }else if(b.dataset.zoom){
      $("lightbox").querySelector("img").src=A[b.dataset.zoom];$("lightbox").showModal();
      $("lightbox").scrollTo(0,0);
    }
  });
  $("lightbox").onclick=e=>{if(e.target===$("lightbox"))$("lightbox").close();};
  window.addEventListener("hashchange",route);
  window.addEventListener("resize",()=>{if(!$("speed").hidden)refresh();});
  window.addEventListener("pagehide",pause);
  setPreset("focus");route();
}
start();
