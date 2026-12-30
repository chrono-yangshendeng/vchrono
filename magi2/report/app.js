"use strict";
const $ = id => document.getElementById(id);
const {clips, rows, warmup} = measurements;
const fixed = (x, n=2) => x == null ? "—" : x.toFixed(n);
const number = i => String(i+1).padStart(2,"0");
const file = c => "compare_videos/"+c.id+".mp4";
const ref = clips[0];
const fast = clips.slice(0,7).reduce((x,y)=>x.time < y.time ? x : y);
const nearest = clips.slice(1,7).reduce((x,y)=>x.ssim > y.ssim ? x : y);
const stats = [
  ["BF16 参考",fixed(ref.time)+" s","01 · vLLM-Omni R20"],
  ["720p 最快",fixed(fast.time)+" s","06 · NVFP4 + Sol + S5"],
  ["相对参考速度",fixed(ref.time/fast.time)+"×","同样生成 250 帧"],
  ["最快档的 SSIM",fixed(fast.ssim,4),"与 01 比较 · "+fixed(fast.psnr_db)+" dB"]
];
$("stats").innerHTML = stats.map(([label,value,sub])=>`<div><small>${label}</small><b>${value}</b><span>${sub}</span></div>`).join("");

// The two original streams share a playhead. Only the selected stream is audible.
const a=$("a"), b=$("b"), seek=$("seek"), pair=[a,b];
let position=2.4, playing=false, ticket=0, sound="A";
const pressed=(el,flag)=>el.setAttribute("aria-pressed",String(flag));
function setSound(choice) {
  sound=choice;
  a.muted=true;
  b.muted=true;
  if(choice==="A") a.muted=false;
  if(choice==="B") b.muted=false;
  for(const id of ["audioA","audioB","mute"]) pressed($(id),id==="audio"+choice || (choice==="off" && id==="mute"));
}
$("audioA").onclick=()=>setSound("A");
$("audioB").onclick=()=>setSound("B");
$("mute").onclick=()=>setSound("off");
function displayTime(t){
  position=Math.min(10,t);
  seek.value=position;
  $("clock").textContent=fixed(position)+" / 10 s";
}
function stop(){
  playing=false;
  ticket++;
  pair.forEach(v=>v.pause());
  $("play").textContent="▶ 同步播放";
}
function jump(t){
  displayTime(t);
  for(const v of pair) if(v.readyState>=1) v.currentTime=t;
}
function warn(){
  stop();
  $("notice").hidden=false;
  $("notice").textContent="当前浏览器未能播放两条视频，请重试或用上方的原片链接打开。";
}
function tick(){
  if(!playing) return;
  if(a.ended || b.ended){stop();displayTime(10);return;}
  displayTime(a.currentTime);
  if(!a.seeking && !b.seeking && Math.abs(a.currentTime-b.currentTime)>.075) b.currentTime=a.currentTime;
  requestAnimationFrame(tick);
}
async function play(){
  if(playing){stop();return;}
  if(position>=9.98) jump(0);
  else jump(position);
  const token=++ticket;
  playing=true;
  $("notice").hidden=true;
  $("play").textContent="Ⅱ 暂停";
  try {
    await Promise.all(pair.map(v=>v.play()));
    if(ticket===token) tick();
  } catch(e){if(ticket===token) warn();}
}
$("play").onclick=play;
seek.oninput=()=>jump(Number(seek.value));
document.querySelectorAll("[data-at]").forEach(btn=>btn.onclick=()=>{stop();jump(+btn.dataset.at);});
function loadClip(side,i){
  stop();
  $("notice").hidden=true;
  const v=side==="A"?a:b,c=clips[i];
  $("sel"+side).value=i;
  $("file"+side).href=file(c);
  const resolution=i===7?"896×512 · 12.5 fps":"720p · 25 fps";
  $("cap"+side).innerHTML=`<b>${fixed(c.time)} s</b><span>${c.engine} · ${resolution}</span><span>${i?"SSIM "+fixed(c.ssim,4):"BF16 参考"}</span>`;
  v.onloadedmetadata=()=>{v.currentTime=position;};
  v.onerror=warn;
  v.src=file(c);
  v.load();
  jump(position);
}
for(const side of ["A","B"]){
  const select=$("sel"+side);
  clips.forEach((c,i)=>select.add(new Option(number(i)+"  "+c.name,i)));
  select.onchange=()=>loadClip(side,+select.value);
  loadClip(side,side==="A"?0:5);
}
setSound(sound);
function gridMode(grid){
  stop();
  $("gridMovie").pause();
  $("grid").hidden=!grid;
  $("pair").hidden=$("transport").hidden=grid;
  pressed($("gridMode"),grid);
  pressed($("pairMode"),!grid);
}
$("pairMode").onclick=()=>gridMode(false);
$("gridMode").onclick=()=>gridMode(true);
$("qrows").innerHTML=clips.map((c,i)=>`<tr class="${i===7?"preview":c===fast?"highlight":""}">
  <td><button class="choose" data-index="${i}" title="在 B 屏查看">${number(i)}　${c.name}<small>${c.engine} · ${i===7?"12.5 fps":"25 fps"}　↖ B 屏</small></button></td>
  <td><span class="bar"><i style="width:${100*c.time/ref.time}%"></i></span>${fixed(c.time)} s</td>
  <td>${i===7?"预览":fixed(ref.time/c.time)+"×"}</td>
  <td>${i?fixed(c.psnr_db)+" dB":"参考"}</td><td>${fixed(c.ssim,4)}</td><td>${fixed(c.pcm_cos,4)}</td>
  <td><a href="${file(c)}" download aria-label="下载 ${number(i)} 原片">MP4 ↓</a></td></tr>`).join("");
$("qrows").onclick=e=>{
  const btn=e.target.closest("button");
  if(!btn)return;
  gridMode(false);
  loadClip("B",+btn.dataset.index);
  $("viewer").scrollIntoView();
};
$("insights").innerHTML=`<p><b>想保留更多参考细节，先看 02</b>${nearest.name} 在 720p 候选中与参考最接近，SSIM 为 ${fixed(nearest.ssim,4)}，音频余弦为 ${fixed(nearest.pcm_cos,4)}。在 2.4 秒暂停，对比火焰的轮廓和灶台两侧的碗碟。</p>
<p><b>想缩短等待，先看 06</b>生成 10 秒视频比 01 少用 ${fixed(ref.time-fast.time)} 秒。和 05 相比，加入 Sol D3 后少用 ${fixed(clips[4].time-fast.time)} 秒，SSIM 降低 ${fixed(clips[4].ssim-fast.ssim,4)}。可切到 7 秒试听对白。</p>`;

// Keep the performance prompt separate from the night-market comparison.
const ok=rows.filter(r=>r.status==="ok");
const byId=id=>rows.find(r=>r.case_id===id);
const series=[
  ["NVFP4 Mixed + Sol + S5","sg_4g_nvfp4_cost_sol","magi2_s5"],
  ["NVFP4 Mixed + S5","sg_4g_nvfp4_cost","magi2_s5"],
  ["FP8 Dense","sg_4g_fp8_u4","off"],
  ["FP8 + Sol D3","sg_4g_fp8_sol","off"],
  ["BF16 · R20","om_4g_bf16_u4_r20","off"]
].map(([name,profile,cache],i)=>({
  name, color:`var(--c${i+1})`, active:true,
  points:ok.filter(r=>r.profile===profile && r.cache===cache && r.res==="720p").sort((x,y)=>x.sec-y.sec)
}));
const metrics=[
  ["生成耗时","e2e_s","秒",600,2],
  ["生成吞吐","fps_eff","帧 / 秒",3,3],
  ["峰值显存","vram_gib","GiB / 卡",200,2],
  ["平均功耗","power_w","W / 卡",1400,0]
];
const durations=[2,5,10,15];
let metric=0, duration=10;
function tabs(id,options,selected,action){
  $(id).replaceChildren();
  options.forEach((label,i)=>{
    const button=document.createElement("button");
    button.textContent=label;
    pressed(button,i===selected);
    button.onclick=()=>{action(i); draw();};
    $(id).append(button);
  });
}
function draw(){
  const [label,field,unit,max,digits]=metrics[metric];
  tabs("metrics",metrics.map(m=>m[0]),metric,i=>metric=i);
  tabs("seconds",durations.map(d=>d+" s"),durations.indexOf(duration),i=>duration=durations[i]);
  const w=$("plot").clientWidth, h=290, left=47, right=w-22, bottom=h-32, top=32;
  const x=t=>left+(right-left)*(t-2)/13;
  const y=v=>bottom-(bottom-top)*v/max;
  let svg=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}随视频时长变化"><text x="0" y="13">${unit}</text>`;
  for(let i=0;i<=4;i++){
    const v=i*max/4;
    svg+=`<path d="M${left} ${y(v)}H${right}" stroke="var(--line)"/><text x="${left-9}" y="${y(v)+4}" text-anchor="end">${v}</text>`;
  }
  for(const t of durations){
    if(t===duration)svg+=`<path d="M${x(t)} ${top}V${bottom}" stroke="var(--soft)" stroke-dasharray="3 4"/>`;
    svg+=`<text x="${x(t)}" y="${h-8}" font-weight="${duration===t?700:400}" text-anchor="middle">${t} s</text>`;
  }
  $("legend").replaceChildren();
  series.forEach(s=>{
    const row=s.points.find(r=>r.sec===duration);
    const key=document.createElement("button");
    pressed(key,s.active);
    key.innerHTML=`<i style="background:${s.color}"></i>${s.name}<b>${row?fixed(row[field],digits):"—"}</b>`;
    key.onclick=()=>{
      if(s.active && series.filter(k=>k.active).length===1)series.forEach(k=>k.active=true);
      else s.active=!s.active;
      draw();
    };
    $("legend").append(key);
    if(!s.active)return;
    const points=s.points.map(r=>x(r.sec)+","+y(r[field])).join(" ");
    svg+=`<polyline points="${points}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linejoin="round"/>`;
    for(const r of s.points){
      svg+=`<circle cx="${x(r.sec)}" cy="${y(r[field])}" r="${r.sec===duration?5.5:4}" fill="${s.color}" stroke="var(--panel)" stroke-width="1.5"><title>${s.name} · ${r.sec} s · ${fixed(r[field],digits)} ${unit}</title></circle>`;
    }
  });
  $("plot").innerHTML=svg+"</svg>";
  $("chartnote").textContent=`已选 ${duration} 秒，读数单位为${unit}。横线占位表示没有完成该项测试。BF16 R20 的 10 秒夜市样片单独计时，未并入标准样例曲线。`;
}
$("plot").style.cursor="pointer";
$("plot").onclick=e=>{
  const box=$("plot").getBoundingClientRect();
  const t=2+13*(e.clientX-box.left-47)/(box.width-69);
  duration=durations.reduce((a,b)=>Math.abs(a-t)<Math.abs(b-t)?a:b);
  draw();
};
draw();
new ResizeObserver(draw).observe($("plot"));
const r0=byId("om_4g_bf16_u4_r0_720p_2s"),r20=byId("om_4g_bf16_u4_r20_720p_2s");
const ten=byId("sg_4g_nvfp4_sol_720p_10s_s5"), fifteen=byId("sg_4g_nvfp4_sol_720p_15s_s5");
$("observations").innerHTML=`<p><b>从 10 秒到 15 秒，显存接近上限</b>NVFP4 Mixed + Sol + S5 从 ${fixed(ten.e2e_s)} 秒增到 ${fixed(fifteen.e2e_s)} 秒，单卡峰值从 ${fixed(ten.vram_gib)} 增到 ${fixed(fifteen.vram_gib)} GiB。15 秒虽跑通，显存余量很小。</p>
<p><b>BF16 的 2 秒样例加速 ${fixed(r0.e2e_s/r20.e2e_s)} 倍</b>vLLM-Omni 从 R0 改为常驻 20 层并启用交错驻留与复制引擎后，耗时从 ${fixed(r0.e2e_s)} 秒降到 ${fixed(r20.e2e_s)} 秒，单卡峰值从 ${fixed(r0.vram_gib)} 升到 ${fixed(r20.vram_gib)} GiB。</p>`;
function profile(r){
  if(r.engine==="vllm-omni") return "vLLM-Omni BF16 R"+r.resident;
  let s=r.profile.includes("fp8")?"FP8":r.profile.includes("w4a4")?"NVFP4 W4A4":"NVFP4 Mixed";
  if(r.profile.includes("sol")) s+=" + Sol D3";
  if(r.profile.includes("kvcpu"))s+=" + KV CPU";
  if(r.cache!=="off") s+=" + "+r.cache.split("_").pop().toUpperCase();
  return "SGLang "+s;
}
function filterRuns(){
  const subset=rows.filter(r=>(!$("engine").value||r.engine===$("engine").value) &&
    (!$("duration").value||r.sec===+$("duration").value) && (!$("state").value||r.status===$("state").value));
  $("count").textContent=`${subset.length} / ${rows.length} 条记录`;
  $("rrows").innerHTML=subset.map(r=>`<tr>
    <td>${profile(r)}</td><td>${r.sec} s</td>
    <td>${r.status==="error"?r.res:r.res==="720p"?"1280×720":"896×512"}</td>
    <td>${r.e2e_s?fixed(r.e2e_s)+" s":"—"}</td><td>${fixed(r.fps_eff,3)}</td>
    <td>${fixed(r.vram_gib)}</td><td>${fixed(r.power_w,1)}</td>
    <td><a href="results/${r.case_id}.json" title="${r.reason||r.case_id}" class="${r.failure?"bad":""}">${r.failure||"完成"} ↗</a></td></tr>`).join("") || '<tr><td colspan="8">没有匹配的记录</td></tr>';
}
["engine","state","duration"].forEach(id=>$(id).onchange=filterRuns);
filterRuns();
$("limits").textContent=`35 组四卡测试中有 ${ok.length} 组完成。4 组生成失败有对应的 CUDA 显存不足日志，另 6 组只记录了 HTTP 503，无法据此判断配置能否装入显存。单卡预热耗时 ${fixed(warmup.e2e_s)} 秒，单卡峰值 ${fixed(warmup.vram_gib)} GiB。`;
