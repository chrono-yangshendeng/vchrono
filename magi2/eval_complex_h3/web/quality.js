const triggers={psnr_db:"PSNR",ssim:"SSIM",stft_cos:"频谱",flicker:"闪烁",motion:"运动",anchor:"首帧",speech_snr:"对白信噪",silent:"静音",different_grid:"异规格"};
// Never round a flagged near-miss up to the actual gate on screen.
const similarity=(v,limit)=>num(v,v!=null&&v<limit&&+num(v,3)>=limit?6:3);
function lossRows(records){
  return records.map(p=>{
    const s=D.quality[p.id], r=s?.relative;
    if(!r)return null;
    const v=s.video,b=D.quality[r.reference]?.video;
    const reasons=(s.review||[]).map(r=>triggers[r]||r);
    return [link("scores/"+p.id+".json",p.scene+" · "+D.goals.find(g=>g.scene===p.scene).title),
      num(p.time,1),num(r.psnr_db),similarity(r.ssim,D.gate.review_if.ssim_below),num(r.pcm_cos,3),similarity(r.stft_cos,D.gate.review_if.stft_cos_below),num(r.snr_db,2),
      ratio(v.mean_flow_px_s,b?.mean_flow_px_s),num(v.flicker_pct-b?.flicker_pct,1),num(v.first_ssim,3),
      {cls:reasons.length?"attention":"",text:esc(reasons.join(" / ")||"未触发")}];
  }).filter(Boolean);
}
function lossOptions(){
  const rows=fresh.filter(p=>p.seconds===+$("ablationLen").value&&p.target===720&&D.quality[p.id]?.relative);
  const gs=[...new Set(rows.map(p=>p.group))], el=$("ablationGroup"), prev=el.value;
  opts(el,gs.map(g=>[g,labels[g]]));
  el.disabled=!gs.length;
  el.value=gs.includes(prev)?prev:gs.includes("MD3")?"MD3":gs[0]||"";
  loss();
}
function loss(){
  const t=+$("ablationLen").value, g=$("ablationGroup").value;
  const cases=fresh.filter(p=>p.seconds===t&&p.target===720&&D.quality[p.id]).sort((a,b)=>a.scene.localeCompare(b.scene));
  const rows=cases.filter(p=>p.group===g), flags=rows.filter(p=>D.quality[p.id].review?.length);
  $("lossTable").innerHTML=table(["场景 ↗","耗时 s","PSNR dB","SSIM","PCM","STFT","SNR dB","光流比","闪烁 Δpp","首帧 SSIM","复核原因"],lossRows(rows));
  $("gateSummary").textContent=`${flags.length} / ${rows.length} 条触发复核。首帧列比较输出与输入图。其他相对指标以本模型同场景 BF16 为基准；MAGI-2 跨引擎，包含数值路径和编码差异。`;
  const screen=D.analysis.summary?.panels[t]?.screen[g];
  if(screen){
    const losses=screen.unflagged_losses.map(key=>key.split("_")[0]);
    $("gateSummary").textContent+=` 遮标初评总分落后自身 BF16 至少 2 分的有 ${screen.visual_losses.length} 条。`;
    if(losses.includes("P09"))$("gateSummary").textContent+=" P09 数值未报警，放大原片确认钥匙仍在，不据初评断言道具丢失。";
  }
  const candidates=cases.filter(p=>["M","H4","MD3","HS","MW"].includes(p.group));
  $("motionTable").innerHTML=table(["场景","版本","光流 px/s","P90","仿射 px/s","有效帧对 %","近静止 %","最长近静止段 s","清晰度","帧差","残差超限 %","RMS dBFS"],
    candidates.map(p=>{
      const s=D.quality[p.id],v=s.video,span=D.analysis.diagnostics?.stills[p.id];
      return [p.scene,label(p.group),num(v.mean_flow_px_s,1),num(v.p90_flow_px_s,1),num(v.affine_px_s,1),
        num(v.affine_valid_pct,1),num(v.near_static_pct,1),span?`${num(span.start_s)}–${num(span.end_s)}`:"—",num(v.lap_var,1),num(v.mean_abs_delta),
        num(v.flicker_pct,1),num(s.audio.rms_dbfs,1)];
    }));
}
function sweep(){
  const series=["MF","MN","MS","MW","MD2","MD3","MD4","MD3S4","MD3S6"];
  const rows=series.map(g=>{
    const id=keyOf(g,state.sweep,10), s=D.quality[id], r=s?.relative, p=fresh.find(x=>x.id===id);
    if(!p||!r)return null;
    return [link("scores/"+id+".json",labels[g].replace("MAGI-2 · ","")),num(p.time,1),num(r.psnr_db),num(r.ssim,3),
      num(r.stft_cos,3),s.review.length?"复核":"—"];
  }).filter(Boolean);
  $("sweep").innerHTML=table(["配置","秒","PSNR","SSIM","STFT","门槛"],rows)+
    `<p class="fine">D 表示开头稠密步数，S 表示缓存预设编号。比较 D2/3/4 时固定 S5，比较 S4/5/6 时固定 D3。W4A4 与 Mixed S5 均用 FA，避免同时改变注意力。</p>`;
  const direct=D.analysis.diagnostics?.direct[state.sweep];
  if(direct){
    const names={MN:"Mixed",MS:"Mixed S5",MW:"W4A4 S5",MD2:"D2 S5",MD3:"D3 S5",MD4:"D4 S5",MD3S4:"D3 S4",MD3S6:"D3 S6"};
    const mode=id=>names[id.split("_")[0]];
    $("sweep").insertAdjacentHTML("beforeend",`<h3>仅改一个参数 · SGLang 内直接比较</h3>`+
      table(["基准 → 改动","耗时变化","PSNR","SSIM","STFT"],direct.map(r=>[
        `${mode(r.reference)} → ${mode(r.id)}`,signed(r.latency_change_pct),num(r.psnr_db),num(r.ssim,3),num(r.stft_cos,3)
      ]))+`<p class="fine">此表改用箭头左侧样片作基准，负值表示更快。相似度衡量两次输出之间的变化，不代表哪一条画面更好。</p>`);
  }
}
function bindQuality(){
  $("ablationLen").onchange=lossOptions;
  $("ablationGroup").onchange=loss;
  choose($("sweepSwitch"),[["P02","穿窗追骑"],["P10","中文卡点"]],"P02",s=>{state.sweep=s;sweep();});
  if(D.files["diagnostic.webp"]){
    const captions={
      diagnostic:"左侧为 MAGI-2 BF16，右侧为 H3 BF16；第三行右侧改用 MAGI-2 Mixed。依次看脸高、票面、敲杯、穿窗和对话轮次。",
      recheck:"前两行见双拱、烛托和雨伞遮挡。第三、四行的钥匙可见。最后两行分别为 H3 原版和加速的独立裁切，眼镜和男方的脸不重叠。",
      edge_10s:"前三列穿窗，后三列中文对白。M / MF 为原版 / FP8；MN / MS 为 Mixed 无缓存 / S5；MW 为 W4A4 S5。MD2、MD3、MD4 默认 S5；末两行只换缓存。",
      edge_15s:"前三列穿窗，后三列中文对白。各行依次为 MAGI-2 BF16、FP8、Mixed D3 S5 和 W4A4 S5。"
    };
    function contact(key){
      $("frameCaption").textContent=captions[key]+" 点击图片放大。";
      $("frameImage").alt=captions[key];
      $("frameLink").href=$("frameImage").src=address(key+".webp");
    }
    $("framePanel").hidden=false;
    choose($("frameSwitch"),[["diagnostic","典型差异"],["recheck","放大复核"],["edge_10s","10 秒消融"],["edge_15s","15 秒长片"]],"diagnostic",contact);
    contact("diagnostic");
  }
  const g=D.gate.review_if;
  $("limits").innerHTML=`<p>${esc(D.analysis.findings?.gate||"触发意味着要对照观看。未触发不等于可以上线。")}</p>
    <p>以下任一条件需复核：PSNR &lt; ${g.psnr_db_below} dB、SSIM &lt; ${g.ssim_below}、STFT 余弦 &lt; ${g.stft_cos_below}、残差超限比例上升超过 ${g.flicker_increase_pp_above} 个百分点、光流比超出 ${g.motion_ratio_outside.join("–")}。</p>
    <p>I2V 首帧 SSIM 降幅超过 ${g.first_frame_ssim_drop_above}、对白相对 SNR &lt; ${g.dialogue_snr_db_below} dB 也要复核。声画事件错位、文字错误和身份漂移需单独检查。</p>
    <p class="fine">所有同规格帧参与 YUV PSNR 和 SSIM。音频按共同长度截取，不做错位补偿。清晰度取拉普拉斯方差中位数，闪烁代理为运动补偿后亮度差超过 10/255 的帧对比例，遮挡也会触发。${link("gate.json","规则 ↗")}</p>`;
}
function route(){
  const id=["watch","loss","records"].includes(location.hash.slice(1))?location.hash.slice(1):"perf";
  document.querySelectorAll("main>section").forEach(el=>el.hidden=el.id!==id);
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+id)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  });
  if(id!=="watch")pause();
  if(id==="perf")perf();
  if(id==="watch"&&!viewer.loaded)showPair();
  if(id==="loss"){lossOptions();sweep();}
  if(id==="records")records();
  scrollTo(0,0);
}
bindPerf();bindPlayer();bindQuality();bindRecords();route();
window.addEventListener("hashchange",route);
