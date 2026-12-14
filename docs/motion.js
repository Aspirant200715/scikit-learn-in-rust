// Play exactly the slider's valid settings. Slow fits never skip a frame.
let active;
export function pausePlayback() { active?.(); }
document.addEventListener("visibilitychange",()=>{ if(document.hidden) pausePlayback(); });
window.addEventListener("pagehide",pausePlayback);

export function player(button,slider,render) {
  const region = button.closest(".chart,.lab,.model-info");
  let timer, resume = false;
  function label(action) {
    button.textContent = action;
    button.setAttribute("aria-label",`${action} ${button.dataset.subject}`);
    button.classList.toggle("playing",action==="Pause");
    region.setAttribute("aria-busy",action==="Pause");
  }
  function pause() {
    if (active!==pause) return;
    clearTimeout(timer);
    active = null;
    resume = slider.valueAsNumber < Number(slider.max);
    label(resume ? "Resume" : "Replay");
  }
  function play() {
    pausePlayback();
    active = pause;
    label("Pause");
    if (!resume || slider.valueAsNumber>=Number(slider.max)) {
      slider.value = slider.min;
      render();
    }
    const steps = (slider.max-slider.min)/Number(slider.step || 1);
    const delay = Math.min(1200,Math.max(70,5500/steps));
    function advance() {
      slider.stepUp();
      render();
      if (slider.valueAsNumber>=Number(slider.max)) pause();
      else timer = setTimeout(advance,delay);
    }
    timer = setTimeout(advance,delay);
  }
  function reset() {
    pause();
    resume = false;
    label("Play");
  }
  button.onclick = () => active===pause ? pause() : play();
  slider.addEventListener("input",()=>{
    pausePlayback();
    resume = slider.valueAsNumber < Number(slider.max);
    label(resume ? "Play" : "Replay");
  });
  new IntersectionObserver(([entry])=>{
    if (!entry.isIntersecting) pause();
  }).observe(region);
  reset();
  return {play,pause,reset};
}

// Preview images and downloads work before the animation data arrives.
async function chart(box) {
  const id = box.dataset.chart;
  const response = await fetch(new URL(`notebooks/${id}.json`,import.meta.url));
  if (!response.ok) return;
  const {initial,frames} = await response.json();
  const image = box.querySelector("img");
  const controls = document.createElement("div");
  controls.className = "timeline";
  const button = document.createElement("button");
  button.className = "play";
  button.dataset.subject = `${id.replaceAll("-"," ")} chart`;
  const slider = document.createElement("input");
  slider.type = "range";
  slider.min = 0;
  slider.max = frames.length-1;
  slider.value = box.dataset.frame ?? initial;
  slider.setAttribute("aria-label",button.dataset.subject);
  function render() {
    const [summary,svg] = frames[slider.valueAsNumber];
    image.alt = summary;
    image.src = `data:image/svg+xml,${encodeURIComponent(svg)}`;
    slider.setAttribute("aria-valuetext",summary);
  }
  controls.append(button,slider);
  box.append(controls);
  slider.oninput = render;
  slider.setAttribute("aria-valuetext",frames[slider.valueAsNumber][0]);
  player(button,slider,render);
}

const visible = new IntersectionObserver(entries=>{
  for (const {target,isIntersecting} of entries) if (isIntersecting) {
    visible.unobserve(target);
    chart(target).catch(()=>{}); // Retain the saved figure when offline.
  }
},{rootMargin:"480px"});
document.querySelectorAll("[data-chart]").forEach(box=>visible.observe(box));
for (const row of document.querySelectorAll(".lab .timeline")) {
  const button = row.querySelector("button"), slider = row.querySelector("input");
  player(button,slider,()=>slider.oninput());
  button.hidden = false;
}

const timings = document.querySelector(".speed table");
if (timings) {
  const bars = new IntersectionObserver(([entry])=>{
    if (!entry.isIntersecting) return;
    for (const row of timings.tBodies[0].rows) {
      const ms = Number(row.lastElementChild.textContent);
      row.style.setProperty("--length",`${100*ms/5}%`);
    }
    timings.classList.add("reveal");
    bars.disconnect();
  });
  bars.observe(timings);
}
