"use strict";
const $=id=>document.getElementById(id);
const D=JSON.parse($("dataset").textContent), A=JSON.parse($("assets").textContent);
const html=s=>String(s??"").replace(/[&<>"']/g,x=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
const fmt=(x,d=2)=>Number.isFinite(x)?x.toFixed(d):"—";
const json=x=>JSON.stringify(x,null,2);
const opts=items=>items.map(([k,v])=>`<option value="${html(k)}">${html(v)}</option>`).join("");
const td=(s,c="")=>`<td class="${c}">${s}</td>`;
const tr=items=>`<tr>${items.map(x=>td(x)).join("")}</tr>`;
const table=(fields,rows)=>`<table><thead><tr>${fields.map(s=>`<th>${html(s)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
const download=(file,bytes,type)=>{
  const a=document.createElement("a");a.download=file;a.href=URL.createObjectURL(new Blob([bytes],{type}));a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
const colors=k=>{
  const base=D.colors[k]||"#a17943";
  return matchMedia("(prefers-color-scheme:dark)").matches?`color-mix(in srgb,${base} 62%,white)`:base;
};
const swatch=k=>`<i class="dot" style="--series:${colors(k)}"></i>`;
const labels=k=>D.labels[k]||k;
const lookup=Object.fromEntries(D.rows.map(r=>[r.id,r]));
const rec=(g,t,s="P02")=>lookup[`${g}_${s}_${t}s_720`];
const hot=(g,t)=>lookup[`${g}_P02_${t}s_720_repeat`]||rec(g,t);
const citation=r=>r.source==="dual"?html(r.label):r.source==="B1"?`<button data-record="${r.id}">${html(r.label)}</button>`:
  `<a href="${html(r.path)}" target="_blank" rel="noopener">${html(r.label)} ↗</a>`;
const source=r=>({first:"首轮",external:"外部",gb200_e:"H3 历史",A1:"A1",B1:"本轮",dual:"本轮同发"})[r.source];
function figure(name,title){
  return A[name]?`<button data-zoom="${name}"><img loading="lazy" alt="${html(title)}" src="${A[name]}"><span>${html(title)}　↗ 放大</span></button>`:"";
}
function narrative(rows){
  return rows.map(([title,body])=>`<h3>${html(title)}</h3><p>${html(body)}</p>`).join("");
}
function headline(){
  const p=hot("P",10),d=hot("D",10);
  $("lead").textContent=D.copy.lead;
  const items=[
    ["Protect104 · 10 秒",fmt(p?.time_s),"秒",`${fmt(p?.fps)} 生成帧/s`],
    ["相对 Dense",d&&p?fmt(d.time_s/p.time_s):"—","×",`Dense ${fmt(d?.time_s)} 秒`],
    ["单卡显存峰值",fmt(p?.peak_gib),"GiB",`KV 分片 ${fmt(p?.kv_gib,3)} GiB`],
    ["实测请求",D.summary.count,"条",`${D.summary.frames.toLocaleString()} 帧 · 含复测`]
  ];
  $("summary").innerHTML=items.map(([t,n,u,b])=>`<div class="stat"><span>${t}</span><strong>${n} <em>${u}</em></strong><small>${b}</small></div>`).join("");
}
const units={time_s:"秒",fps:"帧/s",per_gpu:"帧/s/卡",cost:"美元/成片分钟",peak_gib:"GiB",mean_w:"W"};
const primary=["D","V","H","P","P15","O","ON","SF","SU","S4B","A1MD3","A1HS"];
const preferred=[...primary,"dual","L","S","SO","OS","ONS","OX","R4B","R4G","S4G","Stock","StockD","StockV","HX","LX"];
const rank=k=>preferred.includes(k)?preferred.indexOf(k):100;
const price=()=>Math.max(0,Math.min(100000,Number($("price").value)||0));
const durations=()=>({main:[5,10,15],all:[2,5,10,15],"540":[10]})[$("window").value];
const canvasLabel=r=>r.width&&r.height?`${r.width}×${r.height}`:`${r.target}p`;
// The earlier H3 series has a real 1344×768 canvas. Keep that metadata; it
// belongs in the cross-model comparison but not the 540p preview panel.
function inWindow(r){
  return durations().includes(r.sec)&&($("window").value==="540"?r.target===540:r.target===720||r.source==="gb200_e");
}
function value(r,metric){
  return metric==="cost"&&r.cost!=null ? r.time_s*r.n*price()/(60*r.sec*(r.outputs||1)) : r[metric];
}
function candidates(){
  const map=new Map(),heat=$("heat").value;
  for(const r of D.rows){
    if(r.boundary==="denoise_only"||r.scene==="WOK"||r.prime)continue;
    if(["B1","A1"].includes(r.source)&&r.scene!=="P02")continue;
    if((r.repeat||r.source==="dual")&&heat==="first")continue;
    const id=[r.group,r.target,r.sec].join("_");
    if(heat==="paired"){
      if(r.repeat)map.set(id,lookup[r.repeat]);
      continue;
    }
    if(!map.has(id)||r.repeat)map.set(id,r);
  }
  return [...map.values()].sort((a,b)=>rank(a.group)-rank(b.group)||a.group.localeCompare(b.group)||a.sec-b.sec);
}
let active=new Set(),preset="focus";
function setPreset(key){
  preset=key;
  const rows=candidates();
  active=new Set(rows.filter(r=>key==="all"||key==="b1"&&["B1","dual"].includes(r.source)||
    key==="focus"&&primary.includes(r.group)||key==="rba"&&D.config.profiles[r.group]?.engine==="rba").map(r=>r.group));
  refresh(true);
}
function legend(series){
  const first=new Map();
  for(const r of series)if(!first.has(r.group))first.set(r.group,r);
  $("legend").innerHTML=[...first.values()].map(r=>
    `<label><input type="checkbox" value="${r.group}" ${active.has(r.group)?"checked":""} style="accent-color:${colors(r.group)}">
       ${swatch(r.group)}${html(r.label)}<small>${r.n}× ${html(r.gpu)}</small></label>`).join("");
}
function describe(r){
  const metric=$("metric").value;
  $("datum").innerHTML=`${swatch(r.group)}<b>${html(r.label)} · ${r.n}× ${r.gpu} · ${r.sec}s</b>　${fmt(value(r,metric),metric==="per_gpu"?3:2)} ${units[metric]}　${canvasLabel(r)} @ ${r.rate} fps　${html(r.clock)}${r.source==="B1"?"　"+html(r.id):""}`;
}
function plot(series){
  const id=$("metric").value, chart=$("chart"), xs=durations();
  const rows=series.filter(r=>Number.isFinite(value(r,id)));
  if(!rows.length){chart.innerHTML="<p class='note'>当前筛选无实测点。请选择其他配置或读数。</p>";$("datum").textContent="—";return;}
  const w=Math.max(280,chart.clientWidth),h=chart.clientHeight, left=w<460?42:61, top=25,bottom=32,right=24;
  const useLog=$("log").checked&&rows.every(r=>value(r,id)>0);
  const transform=x=>useLog?Math.log(x):x, inv=x=>useLog?Math.exp(x):x;
  const metrics=rows.map(r=>transform(value(r,id)));
  let lo=useLog?Math.min(...metrics):0,hi=Math.max(...metrics);
  const pad=(hi-lo||1)*.09;
  if(useLog)lo-=pad;
  hi+=pad;
  const x=s=>left+(w-left-right)*(xs.length===1?.5:(s-xs[0])/(xs.at(-1)-xs[0]));
  const height=h-bottom-top,y=v=>top+height*(hi-transform(v))/(hi-lo);
  let svg=`<svg viewBox="0 0 ${w} ${h}" role="group" aria-label="延迟、吞吐与成本对比"><text x="4" y="14" class="tick">${units[id]}</text>`;
  for(let i=0;i<=5;i++){
    const v=inv(lo+(hi-lo)*i/5),pos=y(v);
    svg+=`<path class="grid" d="M${left},${pos} H${w-right}"/><text class="tick" x="${left-8}" y="${pos+4}" text-anchor="end">${fmt(v,v<2?2:v<50?1:0)}</text>`;
  }
  for(const t of xs)svg+=`<text class="tick" x="${x(t)}" y="${h-6}" text-anchor="middle">${t}s</text>`;
  for(const g of new Set(rows.map(r=>r.group))){
    const group=rows.filter(r=>r.group===g);
    const a=group[0], color=colors(g);
    let prev=g==="P15"?rows.find(r=>r.group==="P"&&r.sec===10):null;
    for(const r of group){
      if(prev&&xs.indexOf(r.sec)-xs.indexOf(prev.sec)===1){
        svg+=`<path fill="none" stroke="${color}" stroke-width="${["D","H","P"].includes(g)?3:1.8}" stroke-dasharray="${g==="P15"||r.change!==prev.change?"2 4":a.source==="B1"?"none":"6 4"}" d="M${x(prev.sec)},${y(value(prev,id))} L${x(r.sec)},${y(value(r,id))}"/>`;
      }
      prev=r;
    }
  }
  for(const r of rows){
    const v=value(r,id),title=`${r.label} · ${r.n}×${r.gpu} / ${r.sec}s / ${fmt(v,3)} ${units[id]}`;
    svg+=`<g class="hit" data-id="${r.id}" tabindex="0" transform="translate(${x(r.sec)},${y(v)})" aria-label="${html(title)}"><title>${html(title)}</title>
    <circle r="4.5" fill="${colors(r.group)}" stroke="var(--card)" stroke-width="1.4"/>${r.source==="external"?'<path d="M-6 -6 6 6 M6 -6 -6 6" stroke="var(--ink)" stroke-width="1.4"/>':""}</g>`;
  }
  chart.innerHTML=svg+"</svg>";
  function point(e){
    const hit=e.target.closest(".hit");if(!hit)return;
    chart.querySelector("[data-active]")?.removeAttribute("data-active");
    hit.dataset.active="";describe(lookup[hit.dataset.id]);
  }
  chart.onpointerover=chart.onfocusin=chart.onclick=point;
  describe(rows.find(r=>r.group==="P"&&r.sec===10)||rows[0]);
}
function refresh(rebuild=false){
  const all=candidates().filter(inWindow);
  if(rebuild)legend(all);
  document.querySelectorAll("#sets button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.set===preset));
  const visible=all.filter(r=>active.has(r.group));
  plot(visible);
  const paired=$("heat").value==="paired";
  const scope=paired?"仅保留与复测同进程的配对首条。重新启动后的首条带 prime 后缀，可能不同于最早测量。":"虚线为历史或双副本，× 为外部管线（不按含封装计）。H3 是 24 fps、704p / 768p，旧八卡只有 5 秒点。";
  $("clock").textContent=`实线为本轮穿窗；点线表示切换配置。${scope} 每卡时 $${fmt(price())}；双副本按两条产出分摊。未测与 OOM 不补值。`;
  const comparison=visible.filter(r=>r.sec===Number($("sec").value));
  $("compare").innerHTML=comparison.length?table(["配置","来源","硬件","秒","帧/s","帧/s/卡","GiB","W/卡","$/分钟","帧数","画布","计时边界"],
    comparison.sort((a,b)=>a.time_s-b.time_s).map(r=>tr([swatch(r.group)+citation(r),source(r),`${r.n}× ${r.gpu}`,fmt(r.time_s),
      fmt(r.fps,3),fmt(r.per_gpu,3),fmt(r.peak_gib),fmt(r.mean_w,0),fmt(value(r,"cost")),r.frames,canvasLabel(r),r.boundary==="pair"?"双请求总墙钟":r.boundary==="pipeline"?"管线 · 封装未计或未确认":r.repeat?"含封装 · 复测":paired?"含封装 · 配对首条":"含封装"]))):"当前时长无可比较的记录。";
  $("dual").textContent=(D.dual||[]).map(r=>`并发 2×4 卡 · ${r.sec}s：两条共 ${fmt(r.fps)} 帧/s，${fmt(r.per_gpu,3)} 帧/s/卡，$${fmt(price()*r.gpu_seconds_per_video/(60*r.sec))}/成片分钟。`).join(" ");
}
function timeline(){
  const r=D.raw[$("stepRun").value];if(!r)return;
  const times=Array.from({length:16},(_,i)=>r.stages[`step_${String(i).padStart(2,"0")}_s`]);
  const rank=r.evidence.ranks[0], hits=rank.cache?.cache_dit_hits||[], sparse=rank.resolved==="protect";
  const max=Math.max(...times);
  $("steps").innerHTML=times.map((v,i)=>`<div class="${hits.includes(i)?"skip":sparse&&D.config.protect.steps.includes(i)?"sparse":""}">
    <span class="value">${fmt(v)}</span><i style="height:${v/max*77}%"></i>${i}</div>`).join("");
  $("stepInfo").textContent=`第 0–15 步，rank 0 CUDA 事件秒数。橙色为视频跳步，蓝色为命中 Protect 调度的完整步。全程 ${fmt(r.e2e_s)} 秒，去噪 ${fmt(r.stages.denoise_s)} 秒。`;
}
function ablation(){
  const tests=D.rows.filter(r=>r.source==="B1"&&r.scene==="P02"&&D.config.profiles[r.group].engine==="rba");
  $("kernelTable").innerHTML=table(["请求","E2E s","去噪 s","GiB","KV GiB","跳步","稀疏","v5 调用","调出行","Long Neon","分块","有效 token"],
    tests.map(r=>tr([`<button data-record="${r.id}">${r.id}</button>`,fmt(r.time_s),fmt(r.denoise_s),fmt(r.peak_gib),fmt(r.kv_gib,3),r.hits,r.sparse_calls,r.v5_calls,r.donated_rows,r.long_neon,r.tiled,r.valid_tokens])));
  $("stepRun").innerHTML=opts(tests.map(r=>[r.id,r.id]));
  if(hot("P",10))$("stepRun").value=hot("P",10).id;
  $("stepRun").onchange=timeline;timeline();
  $("hashTable").innerHTML=table(["对照","逐步哈希","RGB","PCM","MP4","去噪节省","E2E 节省"],
    D.summary.exactness.map(r=>tr([r.left+" → "+r.right,r.step_hash_count?(r.different_steps.length?`不同步号 ${r.different_steps}`:`${r.step_hash_count} / ${r.step_hash_count} 一致`):"未采",
      ...[r.rgb_equal,r.pcm_equal,r.mp4_equal].map(b=>b?"一致":"不同"),fmt(r.denoise_saved_pct)+"%",fmt(r.time_saved_pct)+"%"])));
  $("policy").innerHTML=narrative([...D.copy.policy,...D.copy.limits,...D.copy.four_cards]);
  $("ablationPrint").innerHTML=figure("ablation","E2E 瀑布与显存分解")+figure("thermal","五种规格的同进程热复测");
  $("longPrint").innerHTML=figure("long","15 秒扩展实验 · 同时刻穿窗追骑")+figure("four","同机四卡 FP8、Mixed 与八卡 Dense · 穿窗按时长对照");
  $("extended").innerHTML=table(["面板外对照","PSNR","SSIM","LPIPS","PCM","STFT"],
    Object.entries(D.extensions.pairs).map(([k,r])=>tr([html(k.replace(":"," → ")),fmt(r.psnr_db),
      fmt(r.ssim,4),fmt(r.lpips,4),fmt(r.pcm_cos,4),fmt(r.stft_cos,4)])));
}
const fields={lpips:"LPIPS ↓",psnr_db:"PSNR · dB ↑",ssim:"SSIM ↑",pcm_cos:"PCM 余弦 ↑",stft_cos:"STFT 余弦 ↑",snr_db:"音频 SNR · dB ↑",flow:"光流 · px/s",flicker:"运动补偿残差超阈值 · %"};
const clipLabel=(scene,t)=>`${scene} · ${D.config.scenes[scene]} / ${t}s`;
function heatmap(){
  const field=$("score").value, ref=$("reference").value;
  const data=D.quality.filter(r=>r.ref_group===ref);
  const included=["H","P","S4B","O","ON","A1MD3","A1M","S","SF","SU","SO","OS","ONS","OX","R4B","R4G","L","V","S4G"];
  const groups=included.filter(k=>data.some(r=>r.group===k));
  $("medians").innerHTML=table(["相对 "+labels(ref),"样本数","5s 耗时","10s 耗时","PSNR ↑","SSIM ↑","LPIPS ↓","PCM ↑","STFT ↑","SNR dB","光流 px/s"],
    groups.map(k=>{
      const p=D.paired.groups[`${k}:${ref}`], m=p.all.median;
      return tr([swatch(k)+html(labels(k)),p.all.n,fmt(p["5s"].median.time_s),fmt(p["10s"].median.time_s),
        fmt(m.psnr_db),fmt(m.ssim,4),fmt(m.lpips,4),fmt(m.pcm_cos,4),fmt(m.stft_cos,4),fmt(m.snr_db,2),fmt(m.flow,1)]);
    }));
  const rows=D.config.panel.map(([scene,t])=>{
    const sample=data.filter(r=>r.scene===scene&&r.sec===t);
    if(!sample.length)return "";
    const values=sample.map(r=>r[field]).filter(Number.isFinite);
    const min=Math.min(...values),max=Math.max(...values);
    const cols=groups.map(k=>{
      const r=sample.find(x=>x.group===k);
      if(!r||!Number.isFinite(r[field]))return td("—","na");
      let fraction=max===min?.5:(r[field]-min)/(max-min);
      if(field==="lpips")fraction=1-fraction;
      return `<td class="hot" style="--level:${field==="flow"||field==="flicker"?0:3+fraction*24}%" title="${html(r.id)} · ${fmt(r.time_s)}s">${fmt(r[field],["psnr_db","flow","snr_db","flicker"].includes(field)?2:4)}</td>`;
    });
    return `<tr>${td(`<button data-view="${scene}_${t}">${clipLabel(scene,t)}</button>`)}${cols.join("")}</tr>`;
  });
  $("heatmap").innerHTML=table(["场景 → 看片",...groups.map(labels)],rows);
  $("qualityNote").textContent=`${labels(ref)} 为参照。上表为实际配对原片的中位数（耗时按片长分别统计，单位秒），不是热复测；少于 12 条的档位只作单例参照。下表绿色深浅只在同一行内比较，光流与残差不排名。— 表示未配对或无限 PSNR。A1 为历史 4×GB200，夜市沿用首轮编码。`;
}
function dialogue(){
  const [s,sec]=$("utterance").value.split("_"), words=D.speech.results;
  const keys=Object.keys(words).filter(k=>k.endsWith(`_${s}_${sec}s_720`));
  $("transcripts").innerHTML=table(["系统","原台词 / ASR","CER","VAD 后复核","语音活动 s","双脸有效帧","语音 STFT","共同帧","开口 MAE","≤1 MAE"],
    [`<tr>${td("目标")}${td(html(D.speech.script[s][1]),"long")}<td colspan="8"></td></tr>`,...keys.map(k=>{
      const r=words[k],f=D.faces.results[k]?.summary, diag=D.diagnostics[k];
      return `<tr>${td(labels(k.split("_")[0]))}${td(html(r.text)||"未识别","long")}${td(fmt(100*r.cer,1)+"%")}${td(html(r.vad_text)||"未识别","long")}${td(r.activity_s.map(p=>p.map(t=>fmt(t,2)).join("–")).join(" / ")||"—","long")}${td(f?`${f.usable}/${f.frames}`:"—")}${td(fmt(diag?.voice_stft_cos,4))}${td(fmt(diag?.common_visible,0))}${td(fmt(diag?.lip_aperture_mae,4))}${td(fmt(diag?.lip_aperture_mae_le1,4))}</tr>`;
    })]);
}
function quality(){
  const refs=["D","H","O","ON","S","A1M","A1MD3"].filter(k=>D.quality.some(x=>x.ref_group===k));
  $("reference").innerHTML=opts(refs.map(k=>[k,labels(k)]));
  $("score").innerHTML=opts(Object.entries(fields));
  $("score").onchange=$("reference").onchange=heatmap;
  $("utterance").innerHTML=opts(D.config.panel.filter(([s])=>s in D.speech.script).map(([s,t])=>[s+"_"+t,clipLabel(s,t)]));
  $("utterance").onchange=dialogue;
  heatmap();dialogue();
  $("contrasts").innerHTML=table(["左档 − 右档","BF16 参考","Δ LPIPS ↓","画面","Δ PCM ↑","波形","Δ STFT ↑","频谱"],
    Object.entries(D.paired.contrast).map(([pair,metrics])=>{
      const [test,ref]=pair.split(":");
      const delta=["lpips","pcm_cos","stft_cos"].flatMap(field=>{
        const r=metrics[field],wins=field==="lpips"?r.lower:r.higher;
        return [`${fmt(r.mean_scene_delta,4)} (${r.interval95.map(x=>fmt(x,4)).join(", ")})`,`${wins}/${r.pairs}`];
      });
      return tr([test.split("-").map(k=>swatch(k)+html(labels(k))).join(" − "),html(labels(ref)),...delta]);
    }));
  $("perception").innerHTML=narrative(D.copy.perception||[]);
  $("qualityPrint").innerHTML=figure("quality","分片长画质与延迟散点图")+figure("sol","SGLang 跳步与 RBA 逐档对比 · 原图裁切")+figure("particles","粒子与火焰 · 原图裁切")+figure("detail","文字、手部、运镜与遮挡 · 原图裁切");
  $("speechPrint").innerHTML=figure("speech","对白活动段与可见开口程度")+figure("lips","对白关键帧 · 原图裁切");
}
function inspect(id){
  const row=D.raw[id];if(!row)return;
  const cfg=D.runs[row.run]?.profile||D.config.profiles[row.group],gpus=Array.from({length:cfg.n},(_,i)=>i).join(",");
  const ids=D.runs[row.run]?.jobs||[row.repeat_of,id].filter(Boolean);
  const selection=ids.slice(0,ids.indexOf(id)+1).join(" ");
  const keep=cfg.resident===D.config.profiles[row.group].resident?null:cfg.resident;
  const flags=[["B1_EP_TILE",cfg.ep_tile],["B1_FI_TILE",cfg.fi_tile_tokens],["B1_SG_KEEP",keep],["B1_TRIM_DECODE",cfg.trim_before_decode?1:0]].map(([name,v])=>v?`${name}=${v} `:"").join("");
  $("raw").textContent=`按 README 准备 WORK 和 OUT，在新目录、已独占并确认空卡后，按该批次顺序运行至此请求：\nCUDA_VISIBLE_DEVICES=${gpus} B1_RESERVED=${gpus} ${flags}python3 run.py ${row.group} --only ${selection}\n`+
    "复测点含同进程预热；硬件频率与跨进程磁盘 JIT 缓存状态仍可能影响读数。\n\n"+json({config:cfg,request:row});
  $("raw").parentElement.open=true;
}
function records(){
  const q=$("search").value.trim().toLowerCase();
  const rows=D.rows.filter(r=>r.source==="B1"&&[r.id,r.label,r.run,r.gpu].join(" ").toLowerCase().includes(q));
  $("records").innerHTML=rows.length?table(["请求","秒","帧","帧/s","GiB","W/卡","RSS Σ GiB","样本","均间隔 ms","最长 ms","SHA-256"],
    rows.map(r=>tr([`<button data-record="${r.id}">${r.id}</button>`,fmt(r.time_s),r.frames,fmt(r.fps),fmt(r.peak_gib),
      fmt(r.mean_w,1),fmt(r.rss_gib,1),r.samples,fmt(r.mean_gap_ms,1),fmt(r.max_gap_ms,1),r.sha256.slice(0,12)]))):"没有匹配的测量。";
}
function audit(){
  $("coverage").textContent=`本轮 ${D.summary.count} 条已核验请求，${D.summary.samples.toLocaleString()} 个 100 ms 目标采样时刻。各请求平均间隔中位数 ${fmt(D.summary.median_request_mean_gap_ms)} ms，${D.summary.gaps_gt150} 个间隔超过 150 ms，最长 ${fmt(D.summary.max_gap_ms,1)} ms。计时区间合计 ${fmt(D.summary.timed_gpu_h)} GPU·h；不是总占卡账单。`;
  $("method").innerHTML=narrative(D.copy.method);
  $("search").oninput=records;records();inspect(hot("P",10)?.id||Object.keys(D.raw)[0]);
  $("locks").textContent=json({machine:D.machine,commits:D.config.engines,weights:D.config.checkpoints,check_only:D.config.nvfp4_check_only,profiles:D.config.profiles,hybrid:D.config.hybrid,skip:D.config.skip,legacy:D.config.legacy,protect:D.config.protect,long_context:D.config.long_context,sglang_scm_skip:D.config.sglang_scm_skip,software:D.software});
  $("failure").innerHTML=table(["批次","最后阶段","峰值 GiB","说明"],D.failures.map(r=>
    `<tr>${td(html(r.run))}${td(html(r.name))}${td(fmt(r.peak))}${td(html(r.message),"long")}</tr>`));
  $("sources").innerHTML=D.links.map(([url,t])=>`<p><a href="${html(url)}" target="_blank" rel="noopener">${html(t)} ↗</a></p>`).join("")+
    narrative(Object.entries(D.external.notes));
}
