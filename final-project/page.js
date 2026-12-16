const get = id => document.getElementById(id);
const take = get('take');
const seek = get('seek');
const plot = get('graph');
const colors = ['#009fc1','#e4267e'];
const x = i => 1000 * i / (samples.length - 1);
const y = value => 111 - value * 260;
function line(points, stroke, width) {
  const el = document.createElementNS(plot.namespaceURI, 'polyline');
  el.setAttribute('fill','none');
  el.setAttribute('points',points);
  el.setAttribute('stroke',stroke);
  el.setAttribute('stroke-width',width);
  el.setAttribute('vector-effect','non-scaling-stroke');
  plot.append(el);
  return el;
}
colors.forEach((color,h) => line(samples.map((row,i) => x(i)+','+y(row[h+1])).join(' '),color,2));
const cursor = line('', '#171b20', 2);
// The tracking montage uses every second source frame at 30 fps.
function display(frame) {
  const i = frame * 2;
  const [seconds,left,right] = samples[i];
  cursor.setAttribute('points',x(i)+',0 '+x(i)+',116');
  get('left').textContent = 'Left '+Math.round(left*100)+'%';
  get('right').textContent = 'Right '+Math.round(right*100)+'%';
  get('time').value = seconds.toFixed(2)+' s';
  seek.value = frame;
}
seek.oninput = () => {
  take.pause();
  take.currentTime = seek.value / 30 + .001;
  display(Number(seek.value));
};
function refresh() {
  display(Math.min(278,Math.floor(take.currentTime*30+.0001)));
  if (!take.paused) requestAnimationFrame(() => { if (!take.paused) refresh(); });
}
take.onplay = () => {get('play').textContent='Pause';refresh()};
take.onpause = () => {get('play').textContent='Play'};
get('play').onclick = () => take.paused ? take.play() : take.pause();
take.onloadeddata = refresh;
refresh();
let auto = !matchMedia('(prefers-reduced-motion: reduce)').matches;
const videos = Array.from(document.querySelectorAll('video'));
const visible = new Set();
function start(video) {
  video.play().catch(() => {if (video.paused && video !== take) video.controls=true});
}
function label() {
  get('motion').textContent = auto ? 'Pause videos' : 'Play videos';
  get('play').textContent = take.paused ? 'Play' : 'Pause';
}
label();
const observer = new IntersectionObserver(entries => {
  for (const {target,isIntersecting} of entries) {
    if (isIntersecting) {
      visible.add(target);
      if (auto) start(target);
    } else {
      visible.delete(target);
      target.pause();
    }
  }
});
videos.forEach(video => observer.observe(video));
get('motion').onclick = () => {
  auto = !auto;
  visible.forEach(video => auto ? start(video) : video.pause());
  label();
};

// The embedded JPEG keeps canvas pixel access available under file://.
const source = get('source');
function setupMask() {
  const ctx = get('mask').getContext('2d');
  ctx.drawImage(source,0,0);
  const pixels = ctx.getImageData(0,0,452,336);
  const rgb = pixels.data;
  const saturation = new Uint8Array(452*336);
  const hueClass = new Uint8Array(saturation.length);
  for (let i=0;i<saturation.length;i++) {
    const r=rgb[4*i], g=rgb[4*i+1], b=rgb[4*i+2];
    const v=Math.max(r,g,b), delta=v-Math.min(r,g,b);
    if (!delta) continue;
    saturation[i]=Math.round(255*delta/v);
    const sector = v===r ? (g-b)/delta : v===g ? 2+(b-r)/delta : 4+(r-g)/delta;
    const h = Math.round(30*(sector+6))%180;
    if (h>=77 && h<=105 && v>40) hueClass[i]=1;
    if ((h>=163 || h<=7) && v>60) hueClass[i]=2;
    if (h>=20 && h<=37 && v>90) hueClass[i]=3;
  }
  const palette = [[19,22,29],[0,218,255],[255,48,138],[255,222,18]];
  function draw() {
    const cutoff=Number(get('sat').value);
    get('value').value=cutoff;
    for (let i=0;i<saturation.length;i++) {
      rgb.set(palette[saturation[i]>cutoff ? hueClass[i] : 0],4*i);
    }
    ctx.putImageData(pixels,0,0);
  }
  get('sat').oninput=draw;
  draw();
}
if (source.complete) setupMask();
else source.onload=setupMask;
