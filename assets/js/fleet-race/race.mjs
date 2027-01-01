// Runs the race simulator (WebAssembly) and answers questions about a race at any moment.
// Times are race seconds: 0 is the starting gun.

const WINDS = ['light', 'moderate', 'heavy'];
const COURSES = ['W2', 'T2', 'M2+offset', 'W2+offset+skew=6']; // the order the simulator knows them in
const FIELDS = 9; // per boat per second: x, y, heading, speed, deficit, tws, twd, leg, penalty left
const BOATS = 8;
const MAX_SEED = 4294967295;

const turn = (from, to) => ((to - from + 540) % 360) - 180;

export const clock = t => {
  const s = Math.floor(Math.abs(t));
  return `${t < 0 ? '-' : ''}${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

export const raceLink = ({ course, wind, seed }) => `#${course}.${wind}.${seed}`;

export const parseLink = (hash, courses = COURSES) => {
  const [course, wind, seed, ...rest] = decodeURIComponent(hash.replace(/^#/, '')).split('.');
  const ok = courses.includes(course) && WINDS.includes(wind) && /^\d+$/.test(seed) && Number(seed) <= MAX_SEED;
  return ok && !rest.length ? { course, wind, seed: Number(seed) } : null;
};

export async function loadSim(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes);
  const x = instance.exports;
  const floats = name => new Float32Array(x.memory.buffer, x[`${name}_ptr`](), x[`${name}_len`]()).slice();
  const json = name => JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x[`${name}_ptr`](), x[`${name}_len`]())));
  let latest = 0;
  return {
    courses: COURSES,
    winds: WINDS,
    start(options) {
      x.race_new(options.seed, WINDS.indexOf(options.wind), COURSES.indexOf(options.course));
      const mine = ++latest; // the simulator holds one race at a time
      return new Race(options, json('info'), () => {
        if (mine !== latest) throw new Error('a newer race has started');
        const seconds = x.race_step();
        return { seconds, frames: floats('frames'), wind: floats('wind'), results: x.race_done() ? json('results') : null };
      });
    },
  };
}

class Race {
  #step;
  #chunks = []; // the boats, as the simulator hands them over: one array per decision
  #index = []; // which chunk, and where in it, each second is
  #winds = []; // { t, field }

  constructor(options, info, step) {
    Object.assign(this, options, info);
    this.#step = step;
    this.results = null;
    this.out = [];
    this.advance();
  }

  get done() { return this.results !== null; }
  get end() { return this.start + this.#index.length - 1; }

  // Sail to the boats' next decision.
  advance() {
    if (this.done) return;
    const { seconds, frames, wind, results } = this.#step();
    for (let k = 0; k < seconds; k++) this.#index.push([this.#chunks.length, k * BOATS * FIELDS]);
    this.#chunks.push(frames);
    this.#winds.push({ t: this.end, field: wind });
    if (results) {
      this.results = results;
      // when each boat's race ended: the first second it is no longer on any leg
      this.out = results.map((_, i) => {
        let t = this.end;
        while (t > this.start && this.#at(i, t - 1)[7] >= this.legs.length) t--;
        return t;
      });
    }
  }

  sailTo(t) {
    while (!this.done && this.end < t) this.advance();
  }

  // Where playback gets to from t: no further than the race has been sailed, and never back.
  next(t, seconds) { return Math.max(t, Math.min(t + seconds, this.end)); }

  #at(i, second) {
    const [chunk, offset] = this.#index[second - this.start];
    const from = offset + i * FIELDS;
    return this.#chunks[chunk].subarray(from, from + FIELDS);
  }

  #clamp(t) { return Math.min(Math.max(t, this.start), this.end); }

  // Boat i at time t, between the recorded seconds if need be.
  boat(i, t) {
    t = this.#clamp(t);
    const second = Math.floor(t), f = t - second;
    const a = this.#at(i, second), b = f ? this.#at(i, second + 1) : a;
    const mix = k => a[k] + (b[k] - a[k]) * f;
    return {
      x: mix(0), y: mix(1), heading: (a[2] + turn(a[2], b[2]) * f + 360) % 360, speed: mix(3), deficit: mix(4),
      tws: mix(5), twd: a[6] + turn(a[6], b[6]) * f, leg: a[7], penalty: a[8],
    };
  }

  // The wind over the grid: every speed (m/s), then every direction (degrees).
  windAt(t) {
    let lo = 0, hi = this.#winds.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.#winds[mid].t < t) lo = mid + 1; else hi = mid;
    }
    return this.#winds[lo].field;
  }

  target(leg) {
    const at = (this.legs[leg] || []).map(m => this.marks[m]);
    if (!at.length) at.push(this.pin, this.committee);
    return [0, 1].map(k => at.reduce((sum, p) => sum + p[k], 0) / at.length);
  }

  // Boats from first to last: finished, then racing by leg and distance to the next mark, then out.
  order(t) {
    const all = this.boats.map((_, i) => i);
    if (t < 0) return all;
    const key = all.map(i => {
      if (this.#isOut(i, t)) return this.results[i].status === 'finished' ? [0, this.results[i].finish] : [2, this.results[i].points];
      const { x, y, leg } = this.boat(i, t), [tx, ty] = this.target(Math.max(leg, 0));
      return [1, -leg * 1e5 + Math.hypot(tx - x, ty - y)];
    });
    return all.sort((a, b) => key[a][0] - key[b][0] || key[a][1] - key[b][1] || a - b);
  }

  #isOut(i, t) { return this.done && t >= this.out[i]; }

  // What a boat is doing, in a few words.
  state(i, t) {
    if (this.#isOut(i, t)) {
      const { status, finish } = this.results[i];
      return status === 'finished' ? `Finished ${clock(finish)}` : status === 'DSQ' ? 'Disqualified' : 'Did not finish';
    }
    const { leg, penalty } = this.boat(i, t);
    if (penalty > 0) return 'Penalty turns';
    if (leg >= this.legs.length) return 'Done';
    if (leg < 0) return t < 0 ? 'Pre-start' : 'Starting';
    return legNames(this)[leg];
  }

  isOut(i, t) { return this.#isOut(i, t); }
}

// Beat (upwind), reach (across the wind) or run (downwind), numbered, from the lie of the course.
export const legNames = race => {
  const count = {};
  return race.legs.map((marks, k) => {
    if (!marks.length) return 'To the finish';
    const [x, y] = race.target(k), [px, py] = k ? race.target(k - 1) : race.target(race.legs.length - 1);
    const off = Math.abs(Math.atan2(x - px, y - py)) * 180 / Math.PI; // the wind blows from +y
    const kind = off < 60 ? 'Beat' : off > 150 ? 'Run' : 'Reach';
    count[kind] = (count[kind] || 0) + 1;
    return `${kind} ${count[kind]}`;
  });
};
