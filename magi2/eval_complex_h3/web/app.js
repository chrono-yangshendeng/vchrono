"use strict";
const D = JSON.parse(document.querySelector("#dataset").textContent);
const $ = id => document.getElementById(id);
const esc = text => String(text).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const num = (x,d=2) => x == null || !Number.isFinite(x) ? "—" : x.toFixed(d);
const ratio = (a,b) => a != null && b ? num(a/b)+"×" : "—";
const signed = x => (x>0?"+":"")+num(x,1)+"%";
const urls = new Map();
function address(path){
  if(!Object.hasOwn(D.files,path))return path;
  if(!urls.has(path)){
    const image=path.match(/\.(png|webp)$/);
    const body=image?Uint8Array.from(atob(D.files[path]),s=>s.charCodeAt(0)):D.files[path];
    const type=image?`image/${image[1]}`:path.endsWith(".json")?"application/json":path.endsWith(".csv")?"text/csv;charset=utf-8":"text/plain;charset=utf-8";
    urls.set(path,URL.createObjectURL(new Blob([body],{type})));
  }
  return urls.get(path);
}
const link = (url,text) => `<a href="${esc(address(url))}" target="_blank" rel="noreferrer">${esc(text)}</a>`;
const table = (head,rows) => rows.length ? `<table><thead><tr>${head.map(t=>`<th scope="col">${esc(t)}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(c=>`<td${typeof c==="object" && c!==null ? ` class="${c.cls}">${c.text}`:`>${c??"—"}`}</td>`).join("")}</tr>`).join("")}</tbody></table>` : `<p>此筛选下没有已验证的结果。</p>`;
const prose = text => ({cls:"prose",text:esc(text)});
const opts = (node, entries) => node.innerHTML=entries.map(([v,l])=>`<option value="${esc(v)}">${esc(l)}</option>`).join("");
function choose(el, options, value, fn) {
  el.classList.add("seg");
  el.innerHTML=options.map(([v,l])=>`<button data-choice="${v}" aria-pressed="${v===value}">${esc(l)}</button>`).join("");
  el.querySelectorAll("button").forEach(b=>b.onclick=()=>{
    el.querySelectorAll("button").forEach(btn=>btn.setAttribute("aria-pressed",String(btn===b)));
    fn(b.dataset.choice);
  });
}
const scope={new:"复杂实测", historical:"历史标准", night:"历史夜市", external:"外部参考"};
const groups=["M","MD3","MW","H4","HS"];
const labels={...D.labels, B300:"外部 B300", H200:"外部 H200",preview:"Mixed S5 · 540p 预览"};
const short={M:"MAGI-2 BF16",MF:"MAGI-2 FP8",MD3:"Mixed D3 S5",MW:"W4A4 S5",H1:"H3 U1",H2:"H3 U2",H4:"H3 BF16",HS:"H3 SubBlock + 缓存",HF:"H3 MXFP8",HB:"H3 SubBlock",HC:"H3 Cache",H8:"H3 U8",B300:"B300",H200:"H200"};
const colors={M:"var(--mag)",MF:"var(--secondary)",MD3:"var(--sparse)",H4:"var(--h)",HS:"#af4774",HF:"#4589ab",B300:"#9a721c",H200:"#888e99",preview:"var(--quiet)"};
const metricDefs={time:["生成耗时","s",2],throughput:["有效吞吐","帧/s",3],per_gpu:["单卡吞吐","帧/s/GPU",3],peak:["峰值显存","GiB/卡",2],power:["平均功耗","W/卡",0],cost:["单位成本","USD/视频分钟",2]};
const keyOf=(g,s,t)=>`${g}_${s}_${t}s_720`;
const fresh=D.records.filter(p=>p.source==="new");
const measured=(g,t,size=720)=>fresh.find(p=>p.group===g && p.scene==="P02" && p.seconds===t && p.target===size);
const grade=(s,t)=>D.analysis.ratings?.panels[`${s}_${t}s`];
const totals=(t,k)=>D.analysis.ratings?.totals[t]?.[k]?.overall;
const wtl=o=>o?`${o.W} 胜 / ${o.T} 平 / ${o.L} 负`:"尚无遮标评分";
const outcome={W:"胜",T:"平",L:"负"};
const state={duration:10,axis:"time",metric:"time",hidden:new Set(),price:D.price,sweep:"P02"};
const value=p=>state.metric==="cost" ? p.cost*state.price/D.price : p[state.metric];
const scaled=p=>`${num(value(p),metricDefs[state.metric][2])} ${metricDefs[state.metric][1]}`;
const label=g=>short[g]||labels[g]||g;
const isMain=p=>p.source==="new"&&p.purposes.includes("scaling");

function perf(){
  const t=state.duration,m=measured("M",t),h=measured("H4",t),ms=measured("MD3",t),hs=measured("HS",t);
  $("lead").textContent=`穿窗追骑 · ${t} 秒。${m&&h?`两者均计到 MP4 生成。MAGI-2 BF16 的耗时是 H3 BF16 的 ${ratio(m.time,h.time)}。`:"未完成的点不计入比较。"}${ms&&hs?`两种加速档的耗时比为 ${ratio(ms.time,hs.time)}。`:""}`;
  $("kpis").innerHTML=[["M",m],["MD3",ms],["H4",h],["HS",hs]].map(([g,p])=>`<article style="--series:${colors[g]}"><span>${label(g)}</span><b>${num(p?.time,1)} s</b><small>${p?`${num(p.peak,1)} GiB · $${num(p.cost*state.price/D.price)}/分`:"无有效测量"}</small></article>`).join("");
  const pairs=["H1","H2","H4","HS","HF"].flatMap(g=>{
    const now=measured(g,t,768),old=D.records.find(p=>p.source==="historical"&&p.group===g&&p.seconds===t);
    return now||old?[[g==="H4"?"H3 U4":label(g),num(now?.time),num(old?.time),now&&old?signed((now.time/old.time-1)*100):"—"]]:[];
  });
  $("matched").innerHTML=`<div class="scroll">${table(["768p 同规格","新测 s","历史 s","差异"],pairs)}</div><p class="fine">同为 H3 原生 1344×768 / 24 fps。新测为单次穿窗追骑，历史为三次均值；引擎版本、提交路径和提示词有差异。</p>`;
  const pre=measured("MD3",10,540);
  $("takeaway").innerHTML=`<p>5 秒 · 12 场景，MAGI-2 相对 H3 的画面抽检：</p><p>BF16　<b>${wtl(totals(5,"bf16"))}</b><br>加速档　<b>${wtl(totals(5,"fast"))}</b></p><p>${esc(D.analysis.findings?.summary||"仅统计已完成的遮标抽检。")}</p>${pre?`<p class="meta">预览档：10 秒 896×512 / 12.5 fps，${num(pre.time)} s，${num(pre.peak)} GiB。有效序列 58,363 低于 65,536，Sol 回退为稠密注意力；保留 Mixed + S5。</p>`:""}`;
  drawChart();
}

function series(){
  const cards=state.axis==="cards", rows=new Map();
  const keys=["M","MF","MD3","H4","HF","HS"];
  for(const p of D.records){
    const preview=p.target===540&&!cards;
    if(p.source==="night"||value(p)==null)continue;
    if(p.source==="external"&&(!$("published").checked||!cards))continue;
    if(p.source==="historical"&&!$("history").checked)continue;
    if(p.source==="new"&&!isMain(p)&&!preview)continue;
    const g=preview?"preview":cards && /^H[1248]$/.test(p.group) ? "H4" : p.group;
    if(cards?p.seconds!==state.duration:p.n!==4)continue;
    if(!keys.includes(g)&&!preview&&p.source!=="external")continue;
    const id=g+"."+p.source;
    if(!rows.has(id))rows.set(id,{g,src:p.source,points:[]});
    rows.get(id).points.push({...p,group:preview?g:p.group,x:cards?p.n:p.seconds});
  }
  return [...rows.values()];
}

function drawChart(){
  if($("perf").hidden)return;
  const chart=$("chart"),cards=state.axis==="cards", [metric,unit,d]=metricDefs[state.metric];
  const domain=cards?[1,2,4,8]:[5,10,15], all=series(), active=all.filter(s=>!state.hidden.has(s.g));
  $("published").disabled=!cards||state.duration!==10||state.metric==="power";
  $("axisTitle").textContent=`${cards?"GPU 数量":"视频时长"}与${metric}`;
  $("axisNote").textContent=(cards?`${state.duration} 秒 · 1 / 2 / 4 / 8 卡`:"4 卡 · 5 / 10 / 15 秒")+"　实心为新测，空心虚线为历史"+(cards&&state.duration===10?"，菱形为外部":"");
  $("legend").innerHTML=[...new Set(all.map(s=>s.g))].map(g=>`<button data-series="${g}" style="--series:${colors[g]}" aria-pressed="${!state.hidden.has(g)}"><span class="key"></span>${label(g)}</button>`).join("");
  $("legend").querySelectorAll("button").forEach(b=>b.onclick=()=>{
    const g=b.dataset.series;
    state.hidden.has(g)?state.hidden.delete(g):state.hidden.add(g);
    drawChart();
  });
  const points=active.flatMap(s=>s.points);
  const width=Math.max(245,Math.floor(chart.clientWidth)),height=325,L=width<450?48:66,R=28,T=34,B=44;
  const x=a=>L+domain.indexOf(a)*(width-L-R)/(domain.length-1);
  const max=Math.max(.01,...points.map(value)), exp=10**Math.floor(Math.log10(max/4));
  const step=([1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*exp>=max*1.03/4)||12)*exp;
  const y=a=>height-B-a/(step*4)*(height-B-T);
  const svg=[`<svg viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(metric)}"><text x="3" y="15">${unit}</text>`];
  for(let i=0;i<=4;i++) {
    const pos=y(step*i);
    svg.push(`<path d="M${L} ${pos}H${width-R}" stroke="var(--line)"/><text x="${L-9}" y="${pos+4}" text-anchor="end">${+(i*step).toPrecision(4)}</text>`);
  }
  domain.forEach(k=>{
    if(!cards&&k===state.duration)svg.push(`<path d="M${x(k)} ${T}V${height-B}" stroke="var(--quiet)" stroke-dasharray="2 5"/>`);
    svg.push(`<text x="${x(k)}" y="${height-12}" text-anchor="middle">${k}${cards?"×":" s"}</text>`);
  });
  const lookup=[];
  for(const s of active.sort((a,b)=>(a.src==="new")-(b.src==="new"))){
    const color=colors[s.g], historical=s.src==="historical", external=s.src==="external";
    let prev=null;
    for(const tick of domain) {
      const p=s.points.find(q=>q.x===tick);
      if(!p){prev=null;continue;}
      const X=x(tick),Y=y(value(p));
      if(prev&&!external)svg.push(`<path d="M${prev.X} ${prev.Y}L${X} ${Y}" stroke="${color}" fill="none" stroke-width="${historical?1.5:2.5}" ${historical?'stroke-dasharray="5 4" opacity=".8"':""}/>`);
      prev={X,Y};
      const caption=`${scope[p.source]} · ${label(p.group)} · ${p.n}×${p.gpu} · ${p.seconds}s · ${scaled(p)}`;
      const attr=`class="datum" tabindex="0" data-point="${lookup.length}" aria-label="${esc(caption)}" stroke="${color}" fill="${historical||external?"var(--paper)":color}"`;
      svg.push(external?`<path ${attr} d="M${X} ${Y-6}l6 6-6 6-6-6Z"/>`:`<circle ${attr} cx="${X}" cy="${Y}" r="${historical?6.2:3.7}"/>`);
      lookup.push({p,X,Y});
    }
  }
  if(!points.length)svg.push(`<text x="${width/2}" y="160" text-anchor="middle">没有选中的数据</text>`);
  chart.innerHTML=svg.join("")+`</svg><div id="tip" class="hoverbox" hidden></div>`;
  const tip=$("tip");
  chart.querySelectorAll(".datum").forEach(dot=>{
    const {p,X,Y}=lookup[Number(dot.dataset.point)];
    dot.onmouseenter=dot.onfocus=()=>{
      tip.innerHTML=`${scope[p.source]} · ${esc(label(p.group))}<br>${p.n}×${p.gpu}　${p.seconds}s　${scaled(p)}<br>${esc(p.shape)}`;
      tip.hidden=false;
      tip.style.left=Math.max(0,Math.min(width-tip.offsetWidth,X-tip.offsetWidth/2))+"px";
      tip.style.top=(Y>110?Y-tip.offsetHeight-10:Y+10)+"px";
    };
    dot.onmouseleave=dot.onblur=()=>tip.hidden=true;
  });
  const current=points.filter(p=>p.source==="new"&&p.seconds===state.duration&&p.target===720);
  current.sort((a,b)=>(value(a)-value(b))*(["throughput","per_gpu"].includes(state.metric)?-1:1));
  const largest=Math.max(.001,...current.map(value));
  $("rankingTitle").textContent=`${state.duration} 秒 · 720 档（${unit}）`;
  $("rankings").innerHTML=current.map(p=>`<div class="rank" style="--series:${colors[p.group]||colors.H4}"><div><span>${label(p.group)}${cards&&p.group==="H4"?" U4":""}</span><b>${num(value(p),d)}</b></div><div class="rail"><i style="width:${100*value(p)/largest}%"></i></div></div>`).join("")||"<p>请选择新实测系列。</p>";
  $("chartNote").textContent=`口径：MAGI-2 ${measured("M",5)?.shape||"720p @ 25"}；H3 ${measured("H4",5)?.shape||"原生 24 fps"}，历史 H3 为 1344×768 @ 24。连线仅引导阅读，不补点。按 $${num(state.price)}/GPU·h 和请求片长折算，不含冷启动、闲置与转码。${cards?"外部 10 秒参考不含封装，显存为 PyTorch 分配峰值，未公布功耗。":"540p 预览为 896×512 @ 12.5，仅作异规格对照。"}`;
}

function bindPerf(){
  opts($("metric"),Object.entries(metricDefs).map(([id,[title,unit]])=>[id,`${title} · ${unit}`]));
  choose($("sceneStrip"),[["5","5 秒"],["10","10 秒"],["15","15 秒"]],"10",s=>{state.duration=+s;perf();});
  choose($("axisSwitch"),[["time","按时长"],["cards","按卡数"]],"time",s=>{state.axis=s;drawChart();});
  $("metric").onchange=e=>{state.metric=e.target.value;drawChart();};
  $("price").onchange=e=>{
    const n=e.target.valueAsNumber;
    if(Number.isFinite(n)&&n>=0&&n<=9999)state.price=n;
    e.target.value=state.price;
    perf();records();
  };
  $("history").onchange=$("published").onchange=drawChart;
  new ResizeObserver(drawChart).observe($("chart"));
}

function records(){
  const source=$("sourceFilter").value, group=$("profileFilter").value, query=$("search").value.trim().toLowerCase();
  const points=D.records.filter(p=>(!source||source===p.source)&&(!group||group===p.group)&&
        [p.id,labels[p.group],p.shape,p.gpu].join(" ").toLowerCase().includes(query));
  $("count").textContent=`${points.length} 条`;
  $("recordsTable").innerHTML=table(["记录 ↗","来源","GPU","画布 @ fps","秒","帧","耗时 s","帧/s","帧/s/卡","GiB/卡","W/卡","$/分","CRF","间隔均值 ms","最大间隔 ms","计时边界"],
    points.map(p=>[link(p.link,p.id),scope[p.source],`${p.n}×${p.gpu}`,p.shape,p.seconds,p.frames,num(p.time,3),num(p.throughput,3),
      num(p.per_gpu,3),num(p.peak),num(p.power,1),num(p.cost*state.price/D.price),p.crf,num(p.mean_gap,2),num(p.max_gap,1),prose(p.boundary)]));
}
function bindRecords(){
  $("downloadCsv").href=address("measurements.csv");
  $("methods").href=address("README.md");
  opts($("sourceFilter"),[["","全部来源"],...Object.entries(scope)]);
  opts($("profileFilter"),[["","全部版本"],...[...new Set(D.records.map(p=>p.group))].map(g=>[g,labels[g]||g])]);
  $("search").oninput=$("sourceFilter").onchange=$("profileFilter").onchange=records;
  const controls=fresh.filter(p=>p.purposes.includes("supplement")).length;
  $("scope").textContent=`本轮 ${fresh.length} / ${D.planned} 条请求有核验记录，含 ${controls} 条追加画布对照。历史和公开参考不计入完成数。`;
  const e=D.environment;
  $("repro").innerHTML=`<p>${link("results.md","逐场判读")}　${link("summary.json","分组统计")}　${link("config.json","运行矩阵与命令")}　${link("raw/controls.json","追加对照")}　${link("prompts/manifest.json","36 组事件表")}　${link("raw/environment.json","完整环境")}　${link("raw/engine_evidence.json","引擎日志标记")}　${link("gate.json","复核阈值")}　${link("external.json","外部出处")}</p>
    <p class="meta">${e.machine.count}× ${e.machine.gpu} · ${e.machine.memory_mib} MiB/卡 · ${e.machine.logical_cpus} 核 ${e.machine.cpu_arch} · 驱动 ${e.machine.driver} · seed 42 · 并发 1</p>
    <p>SGLang ${e.commits.sglang.slice(0,12)} · vLLM-Omni ${e.commits["vllm-omni"].slice(0,12)}。SGLang 从 POST 到 MP4 可取，Omni 从同步前向到 MP4 封装完成。均不计预热、归档和下载。NVML 目标 100 ms，采样间隔取实际时钟。</p>
    <p>每条新测原片的 x264 码流均核为 CRF 18。SGLang 质量值 64 对应 CRF 18，Omni 直接指定 CRF 18。B 帧设置分别为 3、0。${link("pilot_notes.md","为何隔离 CRF 41 预实验 ↗")}</p>
    <details><summary>配置、权重与运行环境</summary><pre>${esc(JSON.stringify(e,null,2))}</pre></details>
    ${D.missing.length?`<details><summary>缺失记录 · ${D.missing.length}</summary><pre>${esc(D.missing.join("\n"))}</pre></details>`:""}`;
}
