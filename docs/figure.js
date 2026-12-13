// The same projected annotations are used on screen and in the exported PNG.
export function annotate(ctx,pins,project,narrow) {
  const anchors = pins.map(([u,v,text]) => ({...project(u,v),text})).sort((a,b) => a.x-b.x);
  ctx.save();
  ctx.strokeStyle = ctx.fillStyle = "#91e8d0";
  ctx.lineWidth = narrow ? 1.7 : 1.15;
  ctx.font = `${narrow ? 20 : 13}px Plex,monospace`;
  ctx.letterSpacing = "1.4px";
  ctx.stroke(new Path2D("M64 72h12m-6-6v12M640 374h12m-6-6v12"));
  anchors.forEach(({x,y,text},i) => {
    const right = anchors.length===1 ? x>=360 : i===1;
    const sign = right ? 1 : -1;
    const end = right ? 654 : 66;
    const space = ctx.measureText(text).width+10;
    const bend = sign*Math.min(sign*x+68,sign*end-space);
    const top = Math.max(32,y-64);
    ctx.stroke(new Path2D(`M${x} ${y}L${bend} ${top}H${end}m-4 0h8m-4 -4v8`));
    ctx.beginPath();
    ctx.arc(x,y,10,0,2*Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x,y,4,0,2*Math.PI);
    ctx.fill();
    ctx.save();
    ctx.strokeStyle = "#101417";
    ctx.lineWidth = 4;
    ctx.textAlign = right ? "right" : "left";
    ctx.strokeText(text,end,top-11);
    ctx.fillText(text,end,top-11);
    ctx.restore();
  });
  ctx.restore();
}

export function saveFigure(mesh,mark,number,model,setting) {
  const image = document.createElement("canvas");
  image.width = 1440;
  image.height = 1244;
  const ctx = image.getContext("2d");
  ctx.scale(2,2);
  ctx.fillStyle = "#101417";
  ctx.fillRect(0,0,720,622);
  ctx.translate(0,64);
  const fade = ctx.createRadialGradient(360,244,96,360,244,355);
  fade.addColorStop(0,"#63738173");
  fade.addColorStop(1,"#63738100");
  ctx.fillStyle = fade;
  for (let x=8; x<720; x+=22) for (let y=2; y<488; y+=22) ctx.fillRect(x,y,2,2);
  ctx.drawImage(mesh,0,0,720,488);
  mark(ctx,false);
  ctx.font = "13px Plex,monospace";
  ctx.letterSpacing = "1.4px";
  ctx.textAlign = "center";
  const caption = `FIG. ${number}   /   ${model.name.toUpperCase()}`;
  ctx.fillStyle = "#adbac0";
  ctx.fillText(caption,360,514);
  ctx.font = "12px Plex,monospace";
  ctx.letterSpacing = ".6px";
  ctx.fillStyle = "#ff875a";
  ctx.fillText(`${model.label} = ${setting}`,360,539);
  image.toBlob(blob => {
    if (!blob) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${model.id}-${setting}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
  });
}
