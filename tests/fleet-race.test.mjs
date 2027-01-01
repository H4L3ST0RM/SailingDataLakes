// The fleet race page's logic: run with `node --test tests/`.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { loadSim, parseLink, raceLink, clock, legNames } from '../assets/js/fleet-race/race.mjs';

const bytes = await readFile(new URL('../assets/fleet-race/race.wasm', import.meta.url));
const sim = await loadSim(bytes);
const sail = options => {
  const race = sim.start(options);
  while (!race.done) race.advance();
  return race;
};
const W2 = { course: 'W2', wind: 'moderate', seed: 42 };
const full = sail(W2);

test('a race has eight named boats, a course and a wind grid', () => {
  assert.equal(new Set(full.boats.map(b => b.name)).size, 8);
  assert.equal(full.wind, 'moderate');
  assert.equal(full.legs.length, 4);
  assert.equal(full.start, -180);
  assert.ok(full.marks.length >= 2);
});

test('the race ends with a result for every boat', () => {
  const r = full.results;
  assert.equal(r.length, 8);
  assert.ok(r.every(b => ['finished', 'DNF', 'DSQ'].includes(b.status)));
  const places = r.filter(b => b.status === 'finished').map(b => b.points).sort((a, b) => a - b);
  assert.deepEqual(places, places.map((_, i) => i + 1));
});

test('the same settings give the same race, another seed a different one', () => {
  assert.deepEqual(sail(W2).results, full.results);
  assert.notDeepEqual(sail({ ...W2, seed: 43 }).results, full.results);
});

test('starting a race leaves earlier races readable', () => {
  const before = full.boat(0, 100);
  sim.start({ ...W2, seed: 7 }).advance();
  assert.deepEqual(full.boat(0, 100), before);
});

test('boats move smoothly between seconds, and turn the short way round', () => {
  for (let i = 0; i < 8; i++) {
    for (let t = -100; t < 300; t += 7) {
      const a = full.boat(i, t), m = full.boat(i, t + 0.5), b = full.boat(i, t + 1);
      assert.ok(Math.abs(m.x - (a.x + b.x) / 2) < 1e-3 && Math.abs(m.y - (a.y + b.y) / 2) < 1e-3);
      const turn = (x, y) => Math.abs(((y - x + 540) % 360) - 180);
      assert.ok(turn(a.heading, m.heading) <= turn(a.heading, b.heading) / 2 + 1e-3);
    }
  }
});

test('times outside the race are clamped to it', () => {
  assert.deepEqual(full.boat(3, -9999), full.boat(3, full.start));
  assert.deepEqual(full.boat(3, 99999), full.boat(3, full.end));
  assert.equal(full.windAt(-9999).length, full.windAt(99999).length);
});

test('the final order is the finishing order, then DNF, then DSQ', () => {
  const points = full.order(full.end).map(i => full.results[i].points);
  assert.deepEqual(points, [...points].sort((a, b) => a - b));
});

test('before the gun boats keep their places on the list', () => {
  assert.deepEqual(full.order(-60), [0, 1, 2, 3, 4, 5, 6, 7]);
});

test('a boat shows as finished only from its finish time', () => {
  const i = full.results.findIndex(b => b.points === 1), t = full.results[i].finish;
  assert.equal(full.state(i, t + 1), 'Finished ' + clock(t));
  assert.notEqual(full.state(i, t - 2).slice(0, 8), 'Finished');
});

test('a disqualified boat is shown as out only once it is', () => {
  for (let seed = 1; seed < 60; seed++) {
    const race = sail({ ...W2, wind: 'heavy', seed });
    const i = race.results.findIndex(b => b.status === 'DSQ');
    if (i < 0) continue;
    assert.equal(race.state(i, race.end), 'Disqualified');
    assert.notEqual(race.state(i, -170), 'Disqualified');
    return;
  }
  assert.fail('no disqualification in 60 races');
});

test('every course on offer can be raced', () => {
  for (const course of sim.courses) assert.equal(sail({ course, wind: 'light', seed: 5 }).course, course);
});

test('legs are named for how they are sailed', () => {
  assert.deepEqual(legNames(full), ['Beat 1', 'Run 1', 'Beat 2', 'To the finish']);
});

test('a link brings back the same race, and a bad one is ignored', () => {
  const race = { course: 'W2+offset+skew=6', wind: 'heavy', seed: 90210 };
  assert.deepEqual(parseLink(raceLink(race), sim.courses), race);
  for (const bad of ['', '#', '#W9.light.3', '#W2.gale.3', '#W2.light.x', '#W2.light.-4', '#W2.light.99999999999', '#purpose'])
    assert.equal(parseLink(bad, sim.courses), null);
});

test('clocks read as race clocks', () => {
  assert.deepEqual([-60, -5.2, 0, 59.9, 61, 1374].map(clock), ['-1:00', '-0:05', '0:00', '0:59', '1:01', '22:54']);
});

test('playback never jumps back while the race is still being sailed', () => {
  const race = sim.start({ ...W2, seed: 9 });
  race.sailTo(-45);
  assert.ok(race.end >= -45 && !race.done);
  assert.equal(race.next(-45, 0.25), Math.min(-44.75, race.end));
  assert.equal(race.next(-45, 1e6), race.end); // waits at the edge
  assert.equal(race.next(race.end + 50, 1), race.end + 50); // never backwards
  race.sailTo(Infinity);
  assert.ok(race.done);
});
