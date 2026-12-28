"use strict";
const byId = id => document.getElementById(id);
const modelData = JSON.parse(byId("payload").textContent);
const kinds = Object.keys(modelData.weights);
const models = Object.fromEntries(kinds.map(k => [k,unpackWeights(modelData.weights[k])]));
const names = ["CNN", "MLP gate", "Frozen circuit", "Hybrid"];
const cfg = modelData.protocol, seed = modelData.seed;
const nAngles = kinds[3] === "hybrid57" ? 57 : 72;
byId("protocol").textContent = "4 qubits  /  " + nAngles + " angles  /  seed " + seed;
byId("about").textContent = "This page uses one checkpoint per model from seed " + seed +
  ". Each model trained for " + cfg.epochs + (cfg.epochs === 1 ? " epoch" : " epochs") +
  " on " + cfg.train_size.toLocaleString("en-US") + " images. Test means use " +
  cfg.test_size.toLocaleString("en-US") + " held-out digits across " + cfg.seeds.length +
  (cfg.seeds.length === 1 ? " seed." : " seeds.") + " The trainable circuit and the MLP each use " +
  nAngles + " parameters between the same encoder and readout. " +
  (nAngles === 72 ? "Only 57 angle combinations are needed for these measured outputs." :
    "The circuit uses 57 independent coordinates for the measured outputs.");

const pad = byId("pad"), ctx = pad.getContext("2d", {willReadFrequently:true});
const side = pad.width;
const mini = document.createElement("canvas");
mini.width = mini.height = 280;
const miniCtx = mini.getContext("2d", {willReadFrequently:true});
const paths = [
  "M219 73 C139 70 103 186 112 267 C128 412 282 367 308 200 C325 97 270 54 219 73",
  "M153 141 L233 65 L204 350",
  "M107 153 C115 33 313 27 298 132 C292 203 154 288 103 349 Q220 326 321 343",
  "M119 98 Q250 31 285 95 C314 147 242 180 188 201 C348 157 331 340 194 351 Q122 359 99 314",
  "M182 67 L91 247 L331 218 M273 71 L246 362",
  "M303 75 L147 83 L115 212 Q228 152 280 210 C351 293 214 412 103 314",
  "M265 67 Q121 150 123 270 C116 405 316 370 307 256 C298 151 142 203 125 242",
  "M104 88 L322 70 Q228 203 172 355",
  "M213 200 C54 133 184 27 270 80 C350 134 205 213 143 252 C22 349 292 403 299 294 C302 250 256 222 213 200",
  "M283 151 C293 39 128 55 114 163 C110 242 226 252 285 149 Q272 244 198 359"
];
let sample = null, strokes = [], activePointer = null, frame = null, selected = 3;
let predictions = null;

function drawPath(points) {
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  if (points.length === 1) ctx.lineTo(points[0].x + 0.1, points[0].y + 0.1);
  for (let i=1; i<points.length-1; i++) {
    const p = points[i], next = points[i+1];
    ctx.quadraticCurveTo(p.x,p.y,(p.x+next.x)/2,(p.y+next.y)/2);
  }
  if (points.length > 1) ctx.lineTo(points.at(-1).x, points.at(-1).y);
  ctx.stroke();
}

function repaint() {
  ctx.clearRect(0,0,side,side);
  ctx.lineWidth=34;
  ctx.lineJoin=ctx.lineCap="round";
  ctx.strokeStyle="#ffffff";
  if (sample !== null) ctx.stroke(new Path2D(paths[sample]));
  else strokes.forEach(drawPath);
  byId("undo").disabled = strokes.length === 0;
  byId("clear").disabled = strokes.length === 0 && sample === null;
  [...byId("examples").children].forEach((el,i) => {
    el.classList.toggle("active", sample===i);
    el.setAttribute("aria-pressed", String(sample===i));
  });
  if (!frame) frame = requestAnimationFrame(predict);
}

function normalizedInput() {
  // Use the alpha channel only. The dot grid behind the canvas is decorative.
  const raw=ctx.getImageData(0,0,side,side).data;
  let left=side, top=side, right=-1, bottom=-1, sx=0, sy=0, mass=0;
  for(let j=0; j<side*side; j++){
    const a=raw[j*4+3];
    if(a<8) continue;
    const x=j%side, y=Math.floor(j/side);
    left=Math.min(left,x); right=Math.max(right,x);
    top=Math.min(top,y); bottom=Math.max(bottom,y);
    sx+=(x+.5)*a; sy+=(y+.5)*a; mass+=a;
  }
  if(!mass) return null;
  const scale = Math.min(1.4, 200 / Math.max(right-left+1,bottom-top+1));
  const dx = Math.max(5-left*scale, Math.min(275-(right+1)*scale, 140 - sx*scale/mass));
  const dy = Math.max(5-top*scale, Math.min(275-(bottom+1)*scale, 140 - sy*scale/mass));
  miniCtx.clearRect(0,0,280,280);
  miniCtx.drawImage(pad,dx,dy,side*scale,side*scale);
  const pixels=miniCtx.getImageData(0,0,280,280).data;
  const values=new Float64Array(28*28);
  for(let y=0;y<280;y++)for(let x=0;x<280;x++){
    values[Math.floor(y/10)*28+Math.floor(x/10)]+=pixels[4*(280*y+x)+3]/25500;
  }
  return values.map(p=>(p-modelData.mean)/modelData.std);
}

function showPercent(p) {
  if(p >= 0.9995) return ">99.9%";
  if(p > 0 && p < 0.001) return "<0.1%";
  return (100*p).toFixed(1)+"%";
}

function showPredictions() {
  const all = predictions ? new Set(predictions.map(p=>p.digit)) : null;
  byId("status").textContent = !all ? "Waiting for ink" : all.size===1 ? "All predict "+predictions[0].digit : "Models disagree";
  [...byId("rows").children].forEach((el,i)=>{
    const result = predictions?.[i], prob = result?.probabilities[result.digit] || 0;
    el.setAttribute("aria-pressed", String(i===selected));
    el.querySelector(".digit").textContent=result ? result.digit : "–";
    el.querySelector(".score").textContent=result ? showPercent(prob) : "–";
    el.querySelector(".fill").style.width=(prob*100)+"%";
  });
  const detail = predictions?.[selected];
  byId("detailLabel").textContent = names[selected]+" · class scores";
  byId("best").textContent = detail ? "digit "+detail.digit : "";
  const descriptions=[];
  [...byId("bars").children].forEach((el,i)=>{
    const p=detail?.probabilities[i] || 0;
    el.classList.toggle("winner", i===detail?.digit);
    el.querySelector("i").style.height=(p*100)+"%";
    el.title=detail ? i+" · "+(p*100).toFixed(3)+"%" : "";
    descriptions.push(el.title);
  });
  byId("bars").setAttribute("aria-label", detail ? descriptions.join(", ") : "Empty input");
  for(const key of ["angles","z","scales"]){
    const v=predictions?.[3]?.[key];
    [...byId(key).children].forEach((cell,i)=>{
      cell.textContent = v ? v[i].toFixed(3) : "–";
    });
  }
}

function predict() {
  frame=null;
  const x=normalizedInput();
  predictions=x ? kinds.map(kind=>inferDigit(x,models[kind],kind)) : null;
  showPredictions();
}

function point(e) {
  const r=pad.getBoundingClientRect();
  return {x:(e.clientX-r.left)*side/r.width, y:(e.clientY-r.top)*side/r.height};
}
pad.addEventListener("pointerdown", e=>{
  if(activePointer!==null || e.button!==0)return;
  e.preventDefault();
  pad.setPointerCapture(e.pointerId);
  activePointer=e.pointerId;
  sample=null;
  strokes.push([point(e)]);
  repaint();
});
pad.addEventListener("pointermove",e=>{
  if(e.pointerId!==activePointer) return;
  strokes.at(-1).push(point(e));
  repaint();
});
function finish(e) {
  if(activePointer!==e.pointerId)return;
  activePointer=null;
  repaint();
}
for(const event of ["pointerup","pointercancel","lostpointercapture"])pad.addEventListener(event,finish);
byId("clear").onclick=()=>{sample=null;strokes=[];activePointer=null;repaint();};
byId("undo").onclick=()=>{activePointer=null;strokes.pop();repaint();};
paths.forEach((_,i)=>{
  const button=document.createElement("button");
  button.type="button";
  button.textContent=String(i);
  button.setAttribute("aria-label","Sample "+i);
  button.onclick=()=>{activePointer=null;strokes=[];sample=i;repaint();};
  byId("examples").append(button);
  const bar=document.createElement("div");
  bar.className="bar";
  bar.innerHTML='<div class="stem"><i></i></div><span>'+i+'</span>';
  byId("bars").append(bar);
});
kinds.forEach((kind,i)=>{
  const row=document.createElement("button");
  row.type="button";row.className="model";
  row.innerHTML='<span class="name">'+names[i]+'</span><span class="digit"></span>'+
    '<span class="prob"><span class="meter"><i class="fill"></i></span><span class="score"></span></span>'+
    '<span class="test">'+modelData.clean[kind].toFixed(3)+'%</span>';
  row.onclick=()=>{selected=i;showPredictions();};
  byId("rows").append(row);
});
for(const key of ["angles","z","scales"])for(let i=0;i<(key==="scales"?6:4);i++){
  const cell=document.createElement("span");
  cell.title=key==="scales" ? "Channel "+(i+1) : "Qubit "+i;
  byId(key).append(cell);
}
sample=7;
repaint();
