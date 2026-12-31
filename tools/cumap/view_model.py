# SPDX-License-Identifier: BSD-3-Clause
"""Export a verified photos_global_mapper trial as a self-contained HTML file.

From the workspace root, using Python 3.10+ and NumPy:
    python -B tools/cumap/view_model.py \
      work/full-south/south-building/photos_global_mapper/strict/000 \
      --output reports/查看重建.html

The input directory must contain result.json, feature_extractor.log and its
binary model. The original trial's run.json supplies source attribution.
"""

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

import numpy as np
from metrics import count, evaluate, read_images, unpack


def scene_data(folder):
    """Keep all positions and original RGB values, including distant points."""
    with (folder / "points3D.bin").open("rb") as f:
        n = count(f)
        xyz = np.empty((n, 3), dtype=float)
        rgb = np.empty((n, 3), dtype=np.uint8)
        for i in range(n):
            *p, r, g, b, size = unpack(f, "8x3d3B8xQ")
            xyz[i] = p
            rgb[i] = r, g, b
            f.seek(8 * size, 1)
        if f.read(1):
            raise ValueError("unexpected trailing bytes in points3D.bin")
    centers, forwards, ups, names, observations = [], [], [], [], []
    for _, rot, t, _, name, idx, *_ in read_images(folder):
        centers.append(-rot.T @ t)
        forwards.append(rot[2])
        ups.append(-rot[1])
        names.append(name)
        observations.append(len(idx))
    centers = np.array(centers)
    forwards = np.array(forwards)
    axes = facade_basis(xyz, centers, forwards, np.mean(ups, axis=0))
    xyz = xyz @ axes
    low, high = np.percentile(xyz, [4, 96], axis=0)
    origin = (low + high) / 2
    scale = high[0] - low[0]
    points = ((xyz - origin) / scale).astype("<f4")
    camera_xyz = (centers @ axes - origin) / scale
    cameras = [
        [name, obs, *p, *direction]
        for name, obs, p, direction in zip(
            names, observations, camera_xyz, forwards @ axes, strict=True
        )
    ]
    # Planar layout avoids any compression library on the viewing machine.
    binary = points.tobytes() + rgb.tobytes()
    return {
        "count": n,
        "cameras": cameras,
        "data": base64.b64encode(binary).decode("ascii"),
    }


def facade_basis(xyz, centers, forwards, image_up):
    """Estimate an upright façade view for a ground-level photo survey."""
    _, vectors = np.linalg.eigh(np.cov(centers.T))
    up = vectors[:, 0]
    if up @ image_up < 0:
        up = -up
    front = np.cross(vectors[:, 2], up)
    if front @ forwards.mean(axis=0) > 0:
        front = -front
    right = np.cross(up, front)
    # Find the strongest vertical wall at a range of horizontal angles.
    sample = xyz[:: max(1, len(xyz) // 20000)] - np.median(xyz, axis=0)
    x, z = sample @ right, sample @ front
    bound = np.percentile(np.hypot(x, z), 96)
    bins = np.linspace(-bound, bound, 100)

    def score(angle):
        d = x * np.sin(angle) + z * np.cos(angle)
        return np.histogram(d, bins)[0].max()

    angle = max(np.deg2rad(np.arange(-55, 55.25, 0.25)), key=score)
    normal = right * np.sin(angle) + front * np.cos(angle)
    return np.column_stack([np.cross(up, normal), up, normal])


def export(trial, output):
    trial = trial.resolve()
    result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
    if result["status"] != "OK" or result["pipeline"] != "photos_global_mapper":
        raise ValueError("expected a successful photos_global_mapper trial")
    run = json.loads(
        (trial.parents[3] / "run.json").read_text(encoding="utf-8")
    )
    source = run["sources"][result["dataset"]]
    folder = trial / result["model"]
    # Verify all pixel metrics in memory. Never modify the stored trial.
    actual = evaluate(folder, io.BytesIO())
    for key in (
        "registered_names",
        "points",
        "observations",
        "observation_hash",
    ):
        if actual[key] != result[key]:
            raise ValueError(f"trial / model mismatch: {key}")
    for key in ("rmse_px", "p95_px", "mean_track_length"):
        if not np.isclose(actual[key], result[key], atol=1e-10, rtol=1e-10):
            raise ValueError(f"independent evaluation mismatch: {key}")
    log = (trial / "feature_extractor.log").read_text(errors="replace")
    processed = re.findall(r"Processed file \[(\d+)/(\d+)\]", log)
    if not processed or processed[-1][0] != processed[-1][1]:
        raise ValueError("no complete photo count in extraction log")
    scene = scene_data(folder)
    values = {
        "title": result["dataset"].replace("-", " ").title(),
        "credit": source["credit"],
        "mode": result["requested_backend"],
        "registered": len(actual["registered_names"]),
        "images": processed[-1][1],
        "points": f"{actual['points']:,}",
        "observations": f"{actual['observations']:,}",
        "rmse": f"{actual['rmse_px']:.4f}",
        "p95": f"{actual['p95_px']:.4f}",
        "length": f"{actual['mean_track_length']:.2f}",
    }
    page = re.sub(
        r"@@(\w+)@@",
        lambda m: html.escape(str(values[m[1]])),
        PAGE,
    )
    encoded = json.dumps(scene, separators=(",", ":"), allow_nan=False)
    page = page.replace("/*SCENE*/", encoded.replace("<", r"\u003c"))
    if output.suffix.lower() != ".html":
        raise ValueError("expected an .html output path")
    output.write_text(page, encoding="utf-8")
    print(f"{output}  {scene['count']:,} points, {len(scene['cameras'])} poses")


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@title@@ · cuMAP 重建核对</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f4ef;color:#202c30;font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;
 font-variant-numeric:tabular-nums}
main{width:min(94%,1520px);margin:0 auto;padding:clamp(17px,3.4vh,45px) 0 18px}
.row,.toolbar,.controls,header,.views,.group,footer,.brand{display:flex;align-items:center}
.row,header,.toolbar,.controls,footer{justify-content:space-between}
.brand{font-size:12px;gap:10px;color:#4e605f;letter-spacing:.05em}
.brand strong{font-size:16px;letter-spacing:.01em;color:#183938}
.brand i{height:16px;border-left:1px solid #bdc8c4;margin:0 3px}
.run{font:12px Consolas,monospace;color:#526561}
header{margin:15px 0 21px;gap:18px}
h1{margin:0;font-size:clamp(32px,3.4vw,50px);line-height:1.1;letter-spacing:-.045em;font-weight:650}
dl{display:grid;grid-template-columns:repeat(5,auto);gap:clamp(20px,3vw,56px);margin:0}
dt{font-size:12px;color:#53615e;white-space:nowrap}
dd{margin:2px 0 0;line-height:1.25;font-size:clamp(18px,1.7vw,27px);font-weight:600;white-space:nowrap;letter-spacing:-.017em}
dd small{font-size:.67em;color:#55645f;font-weight:400}
.view{position:relative;isolation:isolate;overflow:hidden;border-radius:17px;color:#e8f1ef;
 background:radial-gradient(ellipse 75% 82% at 48% 44%,#233339 0%,#152329 52%,#0d171e 100%);
 box-shadow:0 3px 7px #1021270c,0 15px 28px -21px #0b262c55}
canvas{display:block;width:100%;height:clamp(395px,calc(100svh - 248px),930px);touch-action:none;cursor:grab;outline-offset:-5px}
canvas:active{cursor:grabbing}
.toolbar,.controls{pointer-events:none;position:absolute;left:17px;right:17px;gap:8px}
.toolbar{top:16px}
.controls{bottom:16px}
.views,.group,button,label{pointer-events:auto}
.views,.group,.floating{background:#15232beb;border:1px solid #435058;backdrop-filter:blur(8px);border-radius:10px}
.views,.group{gap:3px;padding:3px}
button{background:transparent;border:0;display:inline-flex;align-items:center;justify-content:center;
 gap:6px;font:inherit;color:inherit;cursor:pointer;white-space:nowrap;font-size:13px;line-height:1;
 padding:10px 14px;border-radius:7px}
button:hover{background:#34484d}
button:focus-visible,canvas:focus-visible{outline:2px solid #88f4d0}
button[aria-pressed=true]{background:#bbeedd;color:#12382f;font-weight:600}
#camera{height:39px;gap:10px}
#camera span{position:relative;width:26px;height:15px;border-radius:12px;background:#66767f}
#camera span::after{content:"";width:11px;height:11px;border-radius:50%;position:absolute;left:2px;top:2px;background:white}
#camera[aria-pressed=true] span{background:#205846}
#camera[aria-pressed=true] span::after{left:13px;background:#abffde}
#camera:hover{border-color:#95c7bc}
.controls{font-size:12px;color:#c8d5d8}
.group button{min-width:33px;padding:9px;color:#f0f6f7}
#zoom{min-width:54px;text-align:center;color:#f0f6f7;font:13px Consolas,monospace}
#reset{border-left:1px solid #4a5a5e;border-radius:0 7px 7px 0;padding:10px 12px;margin-left:3px}
.hint{color:#c1cecf;font-size:12px;background:#101c24b8;padding:8px 11px;border-radius:7px}
.mobile{display:none}
#tooltip{pointer-events:none;position:absolute;background:#cdfcea;color:#0f3330;padding:6px 10px;
 white-space:nowrap;border-radius:6px;font-size:12px;font-weight:600}
footer{align-items:baseline;gap:10px;color:#516260;font-size:12px;margin:16px 1px 0}
footer small{font-size:12px;flex-shrink:0}
.explain{margin:5px 0 0;color:#60706e;font-size:12px}
svg{display:block;flex-shrink:0}
@media(max-width:1020px){
  header{align-items:flex-start;flex-direction:column;gap:13px}
  dl{width:100%;justify-content:space-between;gap:8px}
  canvas{height:clamp(360px,calc(100svh - 295px),780px)}
  footer{flex-direction:column;gap:5px}
}
@media(max-width:600px){
  main{width:94%;padding-top:13px}
  header{margin:10px 0 14px}
  dl{gap:7px 4px;grid-template-columns:repeat(3,1fr)}
  dt{font-size:11px}dd{font-size:17px}
  .run{display:none}
  .toolbar,.controls{left:8px;right:8px}.toolbar{top:8px}.controls{bottom:8px}
  button{font-size:12px;padding:9px 8px}.views{gap:0}
  #camera{height:36px;gap:6px}.desktop{display:none}.mobile{display:inline}
  .hint{padding:5px;font-size:11px;max-width:92px}
  #zoom{min-width:41px;font-size:12px}
  #reset{padding:9px}
  .view{border-radius:12px}
  canvas{height:clamp(320px,calc(100svh - 365px),640px)}
}
</style>
<main>
  <div class="row">
    <div class="brand">
      <svg width="25" height="25" viewBox="0 0 28 28" fill="none" aria-hidden="true">
        <path d="M4 18 9 5 23 9 17 23ZM9 5 17 23M4 18 23 9" stroke="#4a786e" stroke-width="1.45"/>
        <g fill="#145b4c"><circle cx="9" cy="5" r="3.4"/><circle cx="17" cy="23" r="3.2"/>
        <circle cx="4" cy="18" r="3"/></g><circle cx="23" cy="9" r="3.5" fill="#cd612b"/>
      </svg>
      <strong>cuMAP</strong><i></i>COLMAP 官方数据集
    </div>
    <span class="run">global_mapper &nbsp; / &nbsp; @@mode@@</span>
  </div>
  <header>
    <h1>@@title@@</h1>
    <dl>
      <div><dt>注册图像</dt><dd>@@registered@@ <small>/ @@images@@</small></dd></div>
      <div><dt>三维点</dt><dd>@@points@@</dd></div>
      <div><dt>有效观测</dt><dd>@@observations@@</dd></div>
      <div><dt>重投影 RMSE</dt><dd>@@rmse@@ <small>px</small></dd></div>
      <div><dt>重投影 P95</dt><dd>@@p95@@ <small>px</small></dd></div>
    </dl>
  </header>
  <section class="view" aria-label="交互式稀疏点云">
    <canvas id="cloud" tabindex="0" aria-label="点云。方向键旋转，加减键缩放，零键恢复视角。"></canvas>
    <div class="toolbar">
      <div class="views" aria-label="视角">
        <button data-view="oblique" aria-pressed="true">立体</button>
        <button data-view="front" aria-pressed="false">正面</button>
        <button data-view="top" aria-pressed="false">俯视</button>
        <button data-view="all" aria-pressed="false">全范围</button>
      </div>
      <button id="camera" class="floating" aria-pressed="false">相机位置<span></span></button>
    </div>
    <div class="controls">
      <div class="hint"><span class="desktop" id="help">拖动旋转　·　滚轮缩放　·　右键拖动平移　·　双击恢复</span>
      <span class="mobile">拖动旋转<br>双指缩放平移</span></div>
      <div class="group">
        <button id="minus" aria-label="缩小"><svg height="15" width="15" aria-hidden="true"><path stroke="currentColor" stroke-width="1.6" d="M1.5 7.5h12"/></svg></button>
        <output id="zoom" aria-label="视图缩放">100%</output>
        <button id="plus" aria-label="放大"><svg height="15" width="15" aria-hidden="true"><path stroke="currentColor" stroke-width="1.6" d="M1.5 7.5h12M7.5 1.5v12"/></svg></button>
        <button id="reset"><svg height="15" width="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path stroke="currentColor" stroke-width="1.4" d="M2 2v4h4M2 6a6 6 0 1 1 .6 5"/></svg>恢复视角</button>
      </div>
    </div>
    <div id="tooltip" hidden></div>
    <noscript>请启用 JavaScript 以查看离线三维点云。</noscript>
  </section>
  <footer>
    <div>本页展示从 @@images@@ 张原图经 global_mapper 完成的一次稀疏重建。默认聚焦主楼，“全范围”可查看外围散点。相机位置由估计位姿计算。</div>
    <small>数据提供者　@@credit@@</small>
  </footer>
  <p class="explain">每个三维点平均有 @@length@@ 条观测。误差用所有观测的像素坐标独立复算，P95 表示 95% 的观测误差不超过该值。模型没有绝对尺度。</p>
</main>
<script>
"use strict";
const scene=/*SCENE*/;
const $=id=>document.getElementById(id), canvas=$("cloud");
const ctx=canvas.getContext("2d"), tip=$("tooltip"), n=scene.count;
const data=Uint8Array.from(atob(scene.data),c=>c.charCodeAt(0));
scene.data=null;
const points=new Float32Array(data.buffer,0,n*3);
const rgb=new Uint8Array(data.buffer,12*n);
const colors=new Uint32Array(n);
for(let i=0;i<n;i++){
  colors[i]=rgb[3*i] | rgb[3*i+1]<<8 | rgb[3*i+2]<<16 | 255<<24;
}
const buttons=Array.from(document.querySelectorAll("[data-view]"));
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v)), rad=Math.PI/180;
let w,h,dpr,scale,image,pixels,depth,pending=false;
let yaw,pitch,zoom,dx,dy,cameras=false,cameraPoints=[],view="oblique";
function basis(){
  return [Math.cos(yaw),Math.sin(yaw),Math.cos(pitch),Math.sin(pitch)];
}
function schedule(){
  tip.hidden=true;
  if(!pending){pending=true;requestAnimationFrame(draw)}
}
function resize(){
  w=canvas.clientWidth;h=canvas.clientHeight;
  if(!w||!h)return;
  dpr=Math.min(window.devicePixelRatio||1,2,Math.sqrt(4300000/(w*h)));
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  image=ctx.createImageData(canvas.width,canvas.height);
  pixels=new Uint32Array(image.data.buffer);
  depth=new Float32Array(pixels.length);
  scale=Math.min(.74*w,(h-74)*1.34);
  if(view)fit(view);
  schedule();
}
function selectView(name){
  view=name;
  buttons.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===name)));
}
function fit(name){
  selectView(name);
  yaw=(name==="front"||name==="top")?0:25*rad;
  pitch=name==="top"?Math.PI/2:name==="front"?0:7*rad;
  dx=0;dy=name==="top"?0:.026*scale;zoom=1;
  if(name==="all"||cameras){
    const [c,s,cp,sp]=basis();
    let l=-.61,r=.61,b=-.34,t=.34;
    function include(x,y,z){
      const u=c*x-s*z,v=cp*y-sp*(s*x+c*z);
      l=Math.min(l,u);r=Math.max(r,u);b=Math.min(b,v);t=Math.max(t,v);
    }
    if(name==="all"){
      for(let i=0;i<points.length;i+=3)include(points[i],points[i+1],points[i+2]);
    }
    if(cameras)scene.cameras.forEach(a=>include(a[2],a[3],a[4]));
    zoom=Math.min((w-44)/(r-l),(h-124)/(t-b))/scale;
    dx=-(l+r)*scale*zoom/2;
    dy=(t+b)*scale*zoom/2;
  }
  schedule();
}
function draw(){
  pending=false;
  if(!image)return;
  const W=image.width,H=image.height,k=scale*zoom*dpr;
  const cx=W/2+dx*dpr,cy=H/2+dy*dpr,[c,s,cp,sp]=basis();
  pixels.fill(0);depth.fill(-Infinity);
  // Orthographic projection with a per-pixel depth test. The same splat
  // footprint is used for every point. No outlier or track filtering.
  const radius=dpr*clamp(2.12*Math.sqrt(scale*zoom/900),.82,4.3);
  const rr=radius*radius;
  for(let i=0,j=0;i<n;i++,j+=3){
    const x=points[j],y=points[j+1],z=points[j+2];
    const a=s*x+c*z;
    const px=cx+k*(c*x-s*z),py=cy-k*(cp*y-sp*a);
    if(px<-radius||px>=W+radius||py<-radius||py>=H+radius)continue;
    const zView=sp*y+cp*a;
    const minY=Math.max(0,Math.ceil(py-radius)),maxY=Math.min(H-1,Math.floor(py+radius));
    const minX=Math.max(0,Math.ceil(px-radius)),maxX=Math.min(W-1,Math.floor(px+radius));
    for(let iy=minY;iy<=maxY;iy++){
      const row=iy*W,ry=iy-py,limit=rr-ry*ry;
      for(let ix=minX;ix<=maxX;ix++){
        const rx=ix-px,idx=row+ix;
        if(rx*rx<=limit && depth[idx]<zView){
          pixels[idx]=colors[i];depth[idx]=zView;
        }
      }
    }
  }
  ctx.putImageData(image,0,0);
  $("zoom").value=(zoom<.1?(zoom*100).toFixed(1):Math.round(zoom*100))+"%";
  cameraPoints=[];
  if(!cameras)return;
  ctx.save();
  ctx.scale(dpr,dpr);
  for(const [name,num,x,y,z,fx,fy,fz] of scene.cameras){
    const u=(cx+k*(c*x-s*z))/dpr;
    const v=(cy-k*(cp*y-sp*(s*x+c*z)))/dpr;
    cameraPoints.push({u,v,name,num});
    ctx.beginPath();ctx.moveTo(u,v);
    ctx.lineTo(u+13*(c*fx-s*fz),v-13*(cp*fy-sp*(s*fx+c*fz)));
    ctx.strokeStyle="#85ffdebd";ctx.lineWidth=1.4;ctx.stroke();
    ctx.beginPath();ctx.arc(u,v,3,0,2*Math.PI);
    ctx.fillStyle="#88f6d1";ctx.fill();
    ctx.strokeStyle="#123d3e";ctx.lineWidth=1;ctx.stroke();
  }
  ctx.restore();
}
function zoomBy(f,x=0,y=0){
  const next=clamp(zoom*f,.01,18),ratio=next/zoom;
  dx=x+(dx-x)*ratio;dy=y+(dy-y)*ratio;
  zoom=next;selectView("");schedule();
}
function turn(x,y){
  yaw-=x;pitch=clamp(pitch+y,-Math.PI/2,Math.PI/2);
  selectView("");schedule();
}
const normalHint=$("help").textContent;
function showCameras(value){
  cameras=value;
  $("camera").setAttribute("aria-pressed",String(cameras));
  $("help").textContent=cameras?"青色点表示相机中心，短线表示朝向。悬停查看照片信息。":normalHint;
}
function toggle(){
  showCameras(!cameras);
  if(view)fit(view);else schedule();
}
function home(){
  showCameras(false);fit("oblique");
}
function inspect(x,y){
  tip.hidden=true;
  if(!cameras)return;
  let best=null,limit=12;
  for(const p of cameraPoints){
    const d=Math.hypot(p.u-x,p.v-y);
    if(d<limit){best=p;limit=d}
  }
  if(best){
    tip.textContent=best.name+" · "+best.num.toLocaleString("zh-CN")+" 条观测";
    tip.hidden=false;
    tip.style.left=clamp(x+12,8,w-tip.offsetWidth-8)+"px";
    tip.style.top=clamp(y-40,6,h-40)+"px";
  }
}
const pointers=new Map();
function local(e){
  const rect=canvas.getBoundingClientRect();
  return {x:e.clientX-rect.left,y:e.clientY-rect.top};
}
function gesture(){
  const [a,b]=pointers.values();
  if(!b)return a;
  return {x:(a.x+b.x)/2,y:(a.y+b.y)/2,d:Math.max(2,Math.hypot(a.x-b.x,a.y-b.y))};
}
canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId);const p=local(e);
  pointers.set(e.pointerId,p);inspect(p.x,p.y);
};
canvas.onpointermove=e=>{
  const p=local(e);
  if(!pointers.has(e.pointerId)){inspect(p.x,p.y);return}
  const a=gesture();pointers.set(e.pointerId,p);const b=gesture();
  if(b.d || e.buttons===2 || e.buttons===4 || e.shiftKey){
    if(b.d)zoomBy(b.d/a.d,a.x-w/2,a.y-h/2);
    dx+=b.x-a.x;dy+=b.y-a.y;selectView("");schedule();
  }else turn((b.x-a.x)*.007,(b.y-a.y)*.007);
};
canvas.onpointercancel=canvas.onpointerup=e=>pointers.delete(e.pointerId);
canvas.onpointerleave=()=>{if(!pointers.size)tip.hidden=true};
canvas.oncontextmenu=e=>e.preventDefault();
canvas.ondblclick=home;
canvas.addEventListener("wheel",e=>{
  e.preventDefault();const p=local(e);
  const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?h:1);
  zoomBy(Math.exp(clamp(-delta*.0014,-.6,.6)),p.x-w/2,p.y-h/2);
},{passive:false});
canvas.onkeydown=e=>{
  const action={
    ArrowLeft:()=>turn(.1,0),ArrowRight:()=>turn(-.1,0),
    ArrowUp:()=>turn(0,.1),ArrowDown:()=>turn(0,-.1),
    "+":()=>zoomBy(1.2),"=":()=>zoomBy(1.2),"-":()=>zoomBy(1/1.2),
    "0":home,c:toggle
  }[e.key];
  if(action){e.preventDefault();action()}
};
buttons.forEach(b=>b.onclick=()=>fit(b.dataset.view));
$("plus").onclick=()=>zoomBy(1.25);$("minus").onclick=()=>zoomBy(.8);
$("camera").onclick=toggle;$("reset").onclick=home;
window.addEventListener("resize",resize);
resize();
</script>
</html>
"""  # noqa: E501


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.trial, args.output)
