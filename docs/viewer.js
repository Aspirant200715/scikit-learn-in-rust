import * as THREE from "./three/three.module.min.js";
import {models} from "./models.js";
import {annotate,saveFigure} from "./figure.js";
import {player,pausePlayback} from "./motion.js";

const el = id => document.getElementById(id);
const canvas = el("mesh");
const width = 720, height = 488, side = 339*Math.SQRT2, lift = 218;
const divisions = 46;
const home = [Math.PI/4, Math.asin(129/339)];

// Sample a fine mesh, but draw only the two families of grid lines. Using
// screen-space derivatives keeps the wireframe legible without triangle edges.
function terrain() {
  const geo = new THREE.PlaneGeometry(side,side,3*divisions,3*divisions);
  geo.rotateX(-Math.PI/2);
  return new THREE.Mesh(geo, new THREE.ShaderMaterial({
    side:THREE.DoubleSide,
    uniforms:{stroke:{value:1}},
    vertexShader:`
      varying vec2 st;
      varying vec3 slope;
      varying float h;
      void main() {
        st = vec2(uv.x,1.-uv.y);
        slope = normal;
        h = position.y / ${lift}.;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 st;
      varying vec3 slope;
      varying float h;
      uniform float stroke;
      void main() {
        vec2 grid = st * ${divisions}.;
        vec2 area = max(fwidth(grid),vec2(0.0001));
        vec2 dist = abs(fract(grid + .5)-.5)/area;
        vec2 ink = (1.-smoothstep(vec2(0.),vec2(stroke),dist)) * min(vec2(1.),.58/area);
        float wire = max(ink.x,ink.y);
        float light = clamp(dot(normalize(slope),normalize(vec3(-.86,.44,-.42))),0.,1.);
        float tone = clamp(.72*h + .33*light + .4*(.48-st.x),0.,1.);
        vec3 clay = mix(vec3(.095,.08,.09),vec3(.70,.267,.132),tone);
        vec3 thread = mix(vec3(.86,.257,.09),vec3(1.,.925,.78),clamp(tone*1.32,0.,1.));
        gl_FragColor = vec4(mix(clay,thread,wire),1.);
      }`
  }));
}

function point(x,z,y=0) {
  return new THREE.Vector3((x-.5)*side,y,(z-.5)*side);
}

function frame(scene) {
  const corners = [[0,0],[1,0],[1,1],[0,1]];
  const edges = [], curtain = [];
  corners.forEach(([x,z],i) => {
    const [a,b] = corners[(i+1)%4];
    edges.push(point(x,z,-22),point(a,b,-22),point(x,z,-22),point(x,z),point(x,z),point(a,b));
    for (let j=0; j<divisions; j++) {
      const p = point(x+(a-x)*j/divisions,z+(b-z)*j/divisions);
      curtain.push(p,p);
    }
  });
  function lines(points,color,opacity) {
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const material = new THREE.LineBasicMaterial({color,transparent:true,opacity});
    const group = new THREE.LineSegments(geo,material);
    scene.add(group);
    return geo.attributes.position;
  }
  lines(edges,0x85b3b9,.66);
  const stems = lines(curtain,0xff875a,.33);
  const guide = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([point(0,0),point(0,0,144)]),
    new THREE.LineDashedMaterial({color:0x70969b,dashSize:3,gapSize:6})
  );
  guide.computeLineDistances();
  scene.add(guide);
  return {stems,guide};
}

function viewer(context) {
  const renderer = new THREE.WebGLRenderer({canvas,context,alpha:true,antialias:true});
  const camera = new THREE.OrthographicCamera(-360,360,315,-173,1,2400);
  const scene = new THREE.Scene();
  const surface = terrain();
  const {stems,guide} = frame(scene);
  const dots = new THREE.Points(new THREE.BufferGeometry(),
    new THREE.PointsMaterial({color:0x91e8d0,size:10,sizeAttenuation:false,depthTest:false}));
  dots.renderOrder = 2;
  scene.add(surface,dots);
  const positions = surface.geometry.attributes.position;
  const markers = el("markers");
  const ink = markers.getContext("2d");
  let [yaw,pitch] = home;
  let sample;

  function populate(field) {
    sample = field;
    for (const attr of [positions,stems]) {
      for (let i=0; i<attr.count; i+=attr===stems ? 2 : 1) {
        const x = .5+attr.getX(i)/side, z = .5+attr.getZ(i)/side;
        attr.setY(i,lift*field.height(x,z));
      }
      attr.needsUpdate = true;
    }
    surface.geometry.computeVertexNormals();
    surface.geometry.computeBoundingSphere();
    dots.geometry.dispose();
    dots.geometry = new THREE.BufferGeometry().setFromPoints(
      (field.dots || []).map(([x,z]) => point(x,z,lift*field.height(x,z)+3))
    );
    dots.visible = !!field.dots?.length;
  }

  function mark(ctx,narrow) {
    annotate(ctx,sample.pins,(x,z) => {
      const p = point(x,z,lift*sample.height(x,z)).project(camera);
      return {x:(p.x+1)*width/2,y:(1-p.y)*height/2};
    },narrow);
  }

  function draw(w = Math.min(1800,Math.round(canvas.clientWidth*2))) {
    if (!sample || !canvas.clientWidth || context.isContextLost()) return;
    if (markers.width!==w || canvas.width!==w) {
      renderer.setSize(w,Math.round(w*height/width),false);
      markers.width = w;
      markers.height = canvas.height;
      ink.scale(w/width,canvas.height/height);
    }
    surface.material.uniforms.stroke.value = Math.max(1.06,w/965);
    const a = Math.sin(yaw), b = Math.cos(yaw), c = Math.cos(pitch), s = Math.sin(pitch);
    camera.position.set(1100*a*c,1100*s,1100*b*c);
    camera.lookAt(0,0,0);
    guide.position.set(a<0?side:0,0,b<0?side:0);
    // Fit the surface and the plinth, reserving room for the two callouts.
    const floor = -side/2*(Math.abs(a)+Math.abs(b))*s-22*c;
    let ceiling = -floor-22*c;
    for (let i=0; i<positions.count; i++) {
      const y = positions.getY(i)*c-s*(positions.getX(i)*a+positions.getZ(i)*b);
      ceiling = Math.max(ceiling,y);
    }
    const scale = Math.min(1,370/(ceiling-floor));
    camera.left = -360/scale;
    camera.right = 360/scale;
    camera.top = 280/scale+(ceiling+floor)/2;
    camera.bottom = camera.top-height/scale;
    camera.updateProjectionMatrix();
    renderer.render(scene,camera);
    ink.clearRect(0,0,width,height);
    mark(ink,canvas.clientWidth<470);
  }

  // No perpetual animation loop: idle figures draw nothing.
  let pending = 0, intro = 0;
  function redraw() {
    if (!pending) pending = requestAnimationFrame(now => {
      pending = 0;
      if (intro) {
        const t = Math.max(0,(intro-now)/1450);
        yaw = home[0]-.48*t*t;
        if (t>0) redraw();
        else intro=0;
      }
      draw();
    });
  }
  function rotate(dx,dy) {
    intro = 0;
    yaw -= dx;
    pitch = THREE.MathUtils.clamp(pitch+dy,.14,1.46);
    redraw();
  }
  function reset() { intro = 0; [yaw,pitch] = home; pitch = sample?.pitch ?? pitch; redraw(); }
  function enter() {
    if (matchMedia("(prefers-reduced-motion: no-preference)").matches) {
      intro = performance.now()+1450;
      redraw();
    }
  }
  let last;
  canvas.onpointerdown = e => {
    if (!e.isPrimary || e.button!==0) return;
    canvas.setPointerCapture(e.pointerId);
    last = e;
  };
  canvas.onpointermove = e => {
    if (!last || e.pointerId!==last.pointerId) return;
    const speed = 4/canvas.clientWidth;
    rotate((e.clientX-last.clientX)*speed,(e.clientY-last.clientY)*speed);
    last = e;
  };
  canvas.onlostpointercapture = () => { last = null; };
  canvas.ondblclick = el("resetView").onclick = reset;
  canvas.onkeydown = e => {
    const steps = {ArrowLeft:[-.16,0],ArrowRight:[.16,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]};
    if (e.key==="Home") reset();
    else if (steps[e.key]) rotate(...steps[e.key]);
    else return;
    e.preventDefault();
  };
  new ResizeObserver(redraw).observe(canvas);
  document.fonts.ready.then(redraw);
  function save(number,model,value) {
    // Copy immediately after rendering rather than keeping a WebGL buffer alive.
    draw(1440);
    saveFigure(canvas,mark,number,model,value);
    draw();
  }
  return {populate,redraw,reset,save,enter};
}

function start(context) {
  const webgl = context && viewer(context);
  let plot = webgl;
  const dialog = el("modelLab"), select = el("modelSelect"), slider = el("modelValue");
  const figure = el("modelFigure"), slot = el("modelHome"), poster = el("poster");
  let index = 0;
  let from = "", opener;
  const number = i => String(i+1).padStart(2,"0");
  const link = () => history.replaceState(null,"",`#models/${models[index].id}`);
  models.forEach((m,i) => select.add(new Option(`${number(i)} / ${m.name}`,m.id)));
  const animation = player(el("playModel"),slider,update);

  function update() {
    const m = models[index], value = Number(slider.value);
    const field = m.build(value);
    el("modelSetting").value = Number.isInteger(m.range[2]) ? value : value.toFixed(2);
    el("modelResult").value = field.readout;
    const description = `${m.name}. ${m.text} ${field.readout}`;
    if (!plot) {
      poster.alt = description;
      el("staticFigure").href = poster.src = `figures/${m.id}.webp`;
      return;
    }
    canvas.setAttribute("aria-label",description);
    plot.populate(field);
    plot.redraw();
  }
  function choose(i) {
    animation.reset();
    index = (i+models.length)%models.length;
    const m = models[index];
    select.value = m.id;
    el("figureName").textContent = m.name;
    el("figureNumber").textContent = number(index);
    el("modelQuestion").textContent = m.title;
    el("modelText").textContent = m.text;
    el("modelParam").textContent = m.label;
    const reader = el(`book-${m.id}`)?.querySelector("a");
    el("modelBook").hidden = !reader;
    if (reader) el("modelBook").href = reader.href;
    [slider.min,slider.max,slider.step,slider.value] = m.range;
    update();
    plot?.reset();
    if (dialog.open) link();
  }
  function open() {
    pausePlayback();
    from = location.hash.startsWith("#models") ? "" : location.hash;
    opener = document.activeElement;
    slot.style.height = `${slot.offsetHeight}px`;
    el("largeView").append(figure);
    dialog.showModal();
    dialog.scrollTop = 0;
    link();
    plot?.redraw();
  }
  dialog.onclose = () => {
    animation.pause();
    slot.append(figure);
    slot.style.height = "";
    history.replaceState(null,"",from || location.pathname+location.search);
    opener?.focus({preventScroll:true});
    plot?.redraw();
  };
  select.onchange = () => choose(select.selectedIndex);
  slider.oninput = update;
  el("previousModel").onclick = () => choose(index-1);
  el("nextModel").onclick = () => choose(index+1);
  el("modelsLink").onclick = e => { e.preventDefault(); open(); };
  for (const anchor of document.querySelectorAll("[data-lab]")) {
    anchor.onclick = e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      choose(models.findIndex(m=>m.id===anchor.dataset.lab));
      open();
    };
  }
  el("playPreview").onclick = () => { open(); animation.play(); };
  el("exploreModels").onclick = open;
  el("closeModels").onclick = () => dialog.close();
  el("saveFigure").onclick = () => {
    animation.pause();
    plot.save(number(index),models[index],el("modelSetting").value);
  };
  el("lessonModel").onclick = () => {
    const id = document.querySelector(".lessons [aria-pressed=true]").dataset.model;
    choose(models.findIndex(m => m.id===id));
    open();
  };
  el("modelLesson").onclick = () => {
    from = "#playbook";
    opener = null;
    dialog.close();
    document.querySelector(`.lessons [data-model="${models[index].id}"]`).click();
    el("lessonModel").focus({preventScroll:true});
    el("lesson").scrollIntoView();
  };

  function show(active) {
    plot = active ? webgl : null;
    for (const item of [poster,el("staticFigure"),el("staticHint")]) item.hidden = active;
    for (const item of [canvas,el("markers"),el("rotateHelp"),el("resetView"),el("saveFigure"),
                        el("playPreview"),el("playModel"),slider]) {
      item.hidden = !active;
    }
    choose(index);
  }
  canvas.addEventListener("webglcontextlost", () => show(false));
  canvas.addEventListener("webglcontextrestored", () => show(true));
  for (const item of [el("modelsLink"),el("previousModel"),el("nextModel"),figure.querySelector(".model-tools")]) {
    item.hidden = false;
  }
  el("lessonModel").hidden = !document.querySelector(".lessons [aria-pressed=true]").dataset.model;
  const [route,id] = location.hash.split("/");
  if (route==="#models") index = Math.max(0,models.findIndex(m => m.id===id));
  show(!!webgl);
  if (route==="#models") open();
  else if (!route || route==="#home") plot?.enter();
}

start(canvas.getContext("webgl2",{alpha:true,antialias:true}));
