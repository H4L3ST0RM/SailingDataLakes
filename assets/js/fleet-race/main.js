// The fleet race on the page: controls, the leaderboard, and drawing the water.
import { loadSim, parseLink, raceLink, clock } from './race.mjs';

const KNOTS = 1.943844;
const BOAT = 6.91; // metres
const TRAIL = 150; // seconds
const LINGER = 12; // seconds a boat stays in the picture once its race is over
const OPENING = { course: 'W2', wind: 'moderate', seed: 48 }; // the race the page opens with
const FROM = -45; // start watching this long before the gun
const COLORS = {
  'PPO': '#e76624', 'CMA-ES': '#338ced', 'Old school': '#9887ef', 'Shift player': '#d28e05',
  'Pressure hound': '#0aac23', 'DQN': '#e24d8b', 'BC': '#00a888', 'Neuroevolution': '#eb6263',
};
// Water from light wind to strong: sailors look for the dark patches.
const WATER = [[46, 84, 98], [27, 54, 67], [9, 22, 30]];
const WIND_RANGE = { light: [3, 9], moderate: [7, 15], heavy: [12, 22] }; // knots

const $ = id => document.getElementById(id);
const root = $('race'), canvas = $('race-water'), ctx = canvas.getContext('2d');
const play = $('race-play'), seek = $('race-seek'), speed = $('race-speed'), view = $('race-view');
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const field = document.createElement('canvas'), fieldCtx = field.getContext('2d');

let sim, race, now = FROM, playing = false, visible = true, last = 0, told = 0, camera = null, rows = [], announced = false;

const rad = d => d * Math.PI / 180;
const ahead = h => [Math.sin(rad(h)), Math.cos(rad(h))];
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

/* ---------- Races ---------- */

function begin(options) {
  race = sim.start(options);
  race.sailTo(FROM);
  now = FROM;
  camera = null;
  announced = false;
  $('race-wind').value = options.wind;
  $('race-course').value = options.course;
  const [lo, hi] = WIND_RANGE[options.wind];
  $('race-lo').textContent = lo;
  $('race-hi').textContent = `${hi} knots`;
  $('race-note').textContent = '';
  view.replaceChildren(new Option('Leaders', 'leaders'), new Option('Whole course', 'course'),
    ...race.boats.map((b, i) => new Option(b.name, i)));
  rows = race.boats.map((b, i) => {
    const li = document.createElement('li'), button = document.createElement('button');
    button.type = 'button';
    button.innerHTML = '<span class="rank"></span><i></i><b></b><span class="doing"></span><span class="pace"></span>';
    const [rank, dot, name, doing, pace] = button.children;
    dot.style.background = COLORS[b.name];
    name.textContent = b.name;
    button.addEventListener('click', () => { view.value = view.value === String(i) ? 'leaders' : String(i); refresh(); });
    li.append(button);
    return { li, button, rank, doing, pace };
  });
  $('race-board').replaceChildren(...rows.map(r => r.li));
  setPlaying(!calm.matches);
}

function setPlaying(on) {
  if (on && race.done && now >= race.end) { now = FROM; camera = null; }
  playing = on;
  play.textContent = on ? 'Pause' : race.done && now >= race.end ? 'Watch again' : 'Play';
  refresh();
}

/* ---------- Leaderboard and controls ---------- */

function refresh() {
  const order = race.order(now);
  order.forEach((i, place) => {
    const row = rows[i], out = race.isOut(i, now);
    row.li.style.transform = `translateY(${place * 100}%)`;
    row.rank.textContent = now < 0 ? '' : out && race.results[i].status !== 'finished' ? '–' : place + 1;
    row.doing.textContent = race.state(i, now);
    row.pace.textContent = out ? '' : `${(race.boat(i, now).speed * KNOTS).toFixed(1)} kn`;
    row.button.setAttribute('aria-pressed', view.value === String(i));
  });
  $('race-clock').textContent = now < 0 ? `${clock(now).slice(1)} to the start` : clock(now);
  seek.min = race.start;
  seek.max = race.end;
  seek.value = now;
  seek.setAttribute('aria-valuetext', now < 0 ? `${clock(now).slice(1)} before the start` : `${clock(now)} into the race`);
  const winner = race.done && order[0];
  if (race.done && race.isOut(winner, now) && race.results[winner].status === 'finished') {
    if (!announced) $('race-note').textContent = `${race.boats[winner].name} wins in ${clock(race.results[winner].finish)}.`;
    announced = true;
  } else if (announced) {
    announced = false;
    $('race-note').textContent = '';
  }
}

/* ---------- Drawing ---------- */

// The part of the course to show: its centre and half-size in metres.
function frameFor(boats, aspect) {
  const fit = (points, pad, least, most) => {
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, half: clamp(Math.max((y1 - y0) / 2, (x1 - x0) / 2 / aspect) + pad, least, most) };
  };
  if (view.value === 'course') return fit([...race.marks, race.pin, race.committee], 90, 100, 2000);
  const followed = boats[view.value];
  if (followed) return { x: followed.x, y: followed.y, half: 75 };
  const order = race.order(now), racing = order.filter(i => !race.isOut(i, now));
  const pack = now < 0 ? order : racing.length ? racing.slice(0, Math.max(3, Math.ceil(racing.length / 2))) : order.slice(0, 3);
  return fit(pack.map(i => [boats[i].x, boats[i].y]), 32, 65, 260);
}

function paintWind(wind) {
  const [, , nx, , , ny] = race.grid, [lo, hi] = WIND_RANGE[race.wind];
  field.width = nx;
  field.height = ny;
  const image = fieldCtx.createImageData(nx, ny);
  for (let row = 0; row < ny; row++) {
    for (let col = 0; col < nx; col++) {
      const f = clamp((wind[row * nx + col] * KNOTS - lo) / (hi - lo), 0, 1) * (WATER.length - 1);
      const k = Math.min(Math.floor(f), WATER.length - 2), at = ((ny - 1 - row) * nx + col) * 4; // north is up
      for (let c = 0; c < 3; c++) image.data[at + c] = WATER[k][c] + (WATER[k + 1][c] - WATER[k][c]) * (f - k);
      image.data[at + 3] = 255;
    }
  }
  fieldCtx.putImageData(image, 0, 0);
}

// Everything in world coordinates, into a w x h box showing `cam`.
function drawWater(cam, w, h, wind, boats, detailed, corner) {
  const scale = h / 2 / cam.half;
  const X = x => w / 2 + (x - cam.x) * scale, Y = y => h / 2 - (y - cam.y) * scale;
  const [x0, dx, nx, y0, dy, ny] = race.grid;
  ctx.fillStyle = `rgb(${WATER[1]})`;
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(field, X(x0 - dx / 2), Y(y0 + dy * (ny - 0.5)), dx * nx * scale, dy * ny * scale);

  if (detailed) { // wind arrows: longer where it blows harder
    let step = dx;
    while (step * scale < 64) step *= 2;
    const skip = Math.round(step / dx);
    ctx.strokeStyle = 'rgb(241 236 226 / .3)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let row = 0; row < ny; row += skip) {
      for (let col = 0; col < nx; col += skip) {
        const px = X(x0 + dx * col), py = Y(y0 + dy * row), k = row * nx + col;
        if (px < -30 || px > w + 30 || py < -30 || py > h + 30) continue;
        const [fx, fy] = ahead(wind[nx * ny + k] + 180), long = clamp(wind[k] * KNOTS * 1.6, 8, 34) / 2;
        const tip = [px + fx * long, py - fy * long];
        ctx.moveTo(px - fx * long, py + fy * long);
        ctx.lineTo(...tip);
        for (const side of [150, -150]) {
          const [hx, hy] = ahead(wind[nx * ny + k] + 180 + side);
          ctx.moveTo(...tip);
          ctx.lineTo(tip[0] + hx * 5, tip[1] - hy * 5);
        }
      }
    }
    ctx.stroke();
  }

  // the start and finish line, its committee boat, and the marks
  ctx.strokeStyle = '#f1ece2';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 5]);
  ctx.beginPath();
  ctx.moveTo(X(race.pin[0]), Y(race.pin[1]));
  ctx.lineTo(X(race.committee[0]), Y(race.committee[1]));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = '#060607';
  ctx.fillStyle = '#dcc596';
  const size = detailed ? clamp(1.5 * scale, 6, 11) : 3;
  for (const [x, y] of [...race.marks, race.pin]) {
    ctx.beginPath();
    ctx.arc(X(x), Y(y), size, 0, 7);
    ctx.fill();
    ctx.stroke();
  }
  ctx.fillStyle = '#f1ece2';
  const [cx, cy] = [X(race.committee[0]), Y(race.committee[1])];
  ctx.fillRect(cx - size, cy - size * 1.5, size * 2, size * 3);
  ctx.strokeRect(cx - size, cy - size * 1.5, size * 2, size * 3);

  if (!detailed) {
    boats.forEach((b, i) => {
      if (race.isOut(i, now)) return;
      ctx.fillStyle = COLORS[race.boats[i].name];
      ctx.beginPath();
      ctx.arc(X(b.x), Y(b.y), 3, 0, 7);
      ctx.fill();
    });
    return;
  }

  const show = boats.map((_, i) => race.isOut(i, now) ? clamp(1 - (now - race.out[i]) / LINGER, 0, 1) : 1);
  boats.forEach((b, i) => { // where each has been
    if (!show[i]) return;
    ctx.strokeStyle = COLORS[race.boats[i].name];
    ctx.lineWidth = 2;
    const from = Math.max(race.start, Math.ceil(now - TRAIL)), step = 3;
    for (const [a, z, alpha] of [[from, now - TRAIL / 2, .3], [Math.max(from, now - TRAIL / 2), now, .7]]) {
      if (z <= a) continue;
      ctx.globalAlpha = alpha * show[i];
      ctx.beginPath();
      for (let t = a; t < z; t += step) {
        const p = race.boat(i, t);
        ctx.lineTo(X(p.x), Y(p.y));
      }
      const p = race.boat(i, z);
      ctx.lineTo(X(p.x), Y(p.y));
      ctx.stroke();
    }
  });
  ctx.globalAlpha = 1;

  const length = Math.max(BOAT * scale * 1.5, view.value === 'course' ? 18 : 20);
  boats.forEach((b, i) => show[i] === 1 && drawShadow(b, X(b.x), Y(b.y), scale));
  // last place first, so the leaders are drawn on top
  const order = race.order(now).filter(i => show[i]).reverse();
  for (const i of order) {
    ctx.globalAlpha = show[i];
    drawBoat(boats[i], X(boats[i].x), Y(boats[i].y), length, COLORS[race.boats[i].name]);
  }
  ctx.globalAlpha = 1;
  drawNames(order.reverse().map(i => ({
    name: race.boats[i].name, color: COLORS[race.boats[i].name], x: X(boats[i].x), y: Y(boats[i].y),
  })), length, w, h, corner);
}

// Disturbed air behind the sails, which slows boats that sail into it.
function drawShadow(b, x, y, scale) {
  const [wx, wy] = ahead(b.twd), [hx, hy] = ahead(b.heading);
  const tws = b.tws / Math.max(1 - b.deficit, .05);
  let fx = -tws * wx - b.speed * hx, fy = -tws * wy - b.speed * hy;
  const norm = Math.hypot(fx, fy) || 1;
  fx /= norm;
  fy /= norm;
  const long = 10 * BOAT * scale, near = .6 * BOAT * scale, far = near + .12 * long;
  const end = [x + fx * long, y - fy * long];
  const fade = ctx.createLinearGradient(x, y, ...end);
  fade.addColorStop(0, 'rgb(241 236 226 / .2)');
  fade.addColorStop(1, 'rgb(241 236 226 / 0)');
  ctx.fillStyle = fade;
  ctx.beginPath();
  ctx.moveTo(x - fy * near, y - fx * near);
  ctx.lineTo(end[0] - fy * far, end[1] - fx * far);
  ctx.lineTo(end[0] + fy * far, end[1] + fx * far);
  ctx.lineTo(x + fy * near, y + fx * near);
  ctx.fill();
}

function drawBoat(b, x, y, length, color) {
  const twa = ((b.twd - b.heading + 540) % 360) - 180; // positive: wind over the right-hand side
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rad(b.heading));
  ctx.scale(length, length);
  ctx.beginPath(); // bow at the top
  ctx.moveTo(0, -.55);
  ctx.bezierCurveTo(.17, -.25, .2, .1, .14, .45);
  ctx.lineTo(-.14, .45);
  ctx.bezierCurveTo(-.2, .1, -.17, -.25, 0, -.55);
  ctx.fillStyle = color;
  ctx.strokeStyle = '#f1ece2';
  ctx.lineWidth = (length < 24 ? 1 : 1.5) / length;
  ctx.fill();
  ctx.stroke();
  // mainsail: out to the side away from the wind, further out the further off the wind she sails
  const out = rad(clamp(Math.abs(twa) * .55 - 14, 6, 80)) * -Math.sign(twa || 1);
  ctx.translate(0, -.14);
  ctx.rotate(-out);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.quadraticCurveTo(.1 * Math.sign(out), .28, 0, .56);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = (length < 24 ? 1.25 : 2.5) / length;
  ctx.stroke();
  ctx.restore();
}

// Names beside the boats, moved to whichever side is free (`corner` is the small map's). The leaders choose first.
function drawNames(list, length, w, h, corner) {
  ctx.font = '600 13px Figtree, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  const taken = list.map(b => [b.x - length / 3, b.y - length / 3, b.x + length / 3, b.y + length / 3]);
  if (corner) taken.push(corner);
  const hits = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
  for (const b of list) {
    const wide = ctx.measureText(b.name).width + 20, tall = 20, gap = length / 2 + 4;
    const spots = [[gap, -tall / 2], [-gap - wide, -tall / 2], [-wide / 2, -gap - tall], [-wide / 2, gap],
      [gap * .7, -gap - tall * .6], [-gap * .7 - wide, -gap - tall * .6], [gap * .7, gap * .7], [-gap * .7 - wide, gap * .7]];
    const boxes = spots.map(([dx, dy]) => [b.x + dx, b.y + dy, b.x + dx + wide, b.y + dy + tall]);
    const box = boxes.find(s => s[0] > 2 && s[1] > 2 && s[2] < w - 2 && s[3] < h - 2 && !taken.some(o => hits(s, o)));
    if (!box) continue; // no room: the leaderboard still has it
    taken.push(box);
    ctx.fillStyle = 'rgb(6 6 7 / .78)';
    ctx.beginPath();
    ctx.roundRect(box[0], box[1], wide, tall, 3);
    ctx.fill();
    ctx.fillStyle = b.color;
    ctx.fillRect(box[0] + 5, box[1] + 6, 4, 8);
    ctx.fillStyle = '#f1ece2';
    ctx.fillText(b.name, box[0] + 14, box[1] + tall / 2 + .5);
  }
}

function draw(seconds) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const boats = race.boats.map((_, i) => race.boat(i, now)), wind = race.windAt(now);
  const goal = frameFor(boats, w / h), ease = camera ? 1 - Math.exp(-seconds * 4) : 1;
  camera = camera ? Object.fromEntries(Object.keys(goal).map(k => [k, camera[k] + (goal[k] - camera[k]) * ease])) : goal;
  paintWind(wind);
  if (view.value === 'course') return drawWater(camera, w, h, wind, boats, true);
  // the whole course in the corner, with the part on show outlined
  const ys = [...race.marks, race.pin, race.committee].map(p => p[1]), xs = [...race.marks, race.pin, race.committee].map(p => p[0]);
  const all = { x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2, half: (Math.max(...ys) - Math.min(...ys)) / 2 + 90 };
  const mh = Math.min(h * .46, w * .42, 230), mw = Math.min(mh * clamp(((Math.max(...xs) - Math.min(...xs)) / 2 + 110) / all.half, .5, 1), w * .36);
  drawWater(camera, w, h, wind, boats, true, [w - mw - 10, 10, w - 10, 10 + mh]);
  ctx.save();
  ctx.translate(w - mw - 10, 10);
  ctx.beginPath();
  ctx.rect(0, 0, mw, mh);
  ctx.clip();
  drawWater(all, mw, mh, wind, boats, false);
  const s = mh / 2 / all.half, hw = camera.half * w / h;
  ctx.strokeStyle = '#f1ece2';
  ctx.lineWidth = 1;
  ctx.strokeRect(mw / 2 + (camera.x - hw - all.x) * s, mh / 2 - (camera.y + camera.half - all.y) * s, hw * 2 * s, camera.half * 2 * s);
  ctx.strokeStyle = '#57524a';
  ctx.strokeRect(.5, .5, mw - 1, mh - 1);
  ctx.restore();
}

/* ---------- Running ---------- */

function tick(ms) {
  requestAnimationFrame(tick);
  const seconds = Math.min((ms - last) / 1000, .1);
  last = ms;
  if (!visible) return;
  const until = performance.now() + 9; // sail ahead of what is on screen, a little per frame
  while (!race.done && performance.now() < until) race.advance();
  if (playing) {
    now = race.next(now, seconds * Number(speed.value));
    if (race.done && now >= race.end) setPlaying(false);
  }
  draw(seconds);
  if (ms - told > 180) { told = ms; refresh(); }
}

async function load() {
  const response = await fetch(root.dataset.sim);
  if (!response.ok) throw new Error(`simulator: ${response.status}`);
  sim = await loadSim(await response.arrayBuffer());
  begin(parseLink(location.hash, sim.courses) || OPENING);
  root.classList.add('ready');

  $('race-setup').addEventListener('submit', e => {
    e.preventDefault();
    begin({ course: $('race-course').value, wind: $('race-wind').value, seed: Math.floor(Math.random() * 1e6) });
  });
  play.addEventListener('click', () => setPlaying(!playing));
  seek.addEventListener('input', () => { now = Number(seek.value); camera = null; if (!playing) setPlaying(false); });
  view.addEventListener('change', refresh);
  $('race-link').addEventListener('click', async () => {
    const url = location.href.split('#')[0] + raceLink(race);
    try {
      await navigator.clipboard.writeText(url);
      $('race-note').textContent = 'Link copied. It opens this exact race.';
    } catch {
      $('race-note').textContent = url;
    }
  });
  addEventListener('hashchange', () => { const linked = parseLink(location.hash, sim.courses); if (linked) begin(linked); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  requestAnimationFrame(ms => { last = ms; tick(ms); });
}

load().catch(error => {
  console.error(error);
  $('race-wait').textContent = 'The race didn’t load. Reload the page to try again.';
});
