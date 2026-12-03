import * as THREE from 'three';

// Live race from racing/live.py: the page asks for sim steps as they fall due (50 a second) and
// draws the drone DELAY steps behind, blended between the two steps either side. Same
// step(dt) -> { position, quaternion, actions, life, spin } shape as scripted.js. Each step also
// carries the next two gates, each fully oriented; when they change (a gate passed, or a new race)
// `changed` is set. `race` has what the race card shows. The frame format is written out above
// Race.step in racing/live.py.

const HZ = 50; // control_hz in sim/params.py
const DELAY = 3; // steps (60 ms), so there's nearly always a newer step to blend towards
const MAX_ASK = 5; // steps per request, racing/live.py won't send more
const KEEP = 40; // poses kept, plenty for DELAY

// sim is z up, three.js is y up: (x, y, z) sim -> (x, z, -y). Same swap for quaternions
const toThree = ([x, y, z]) => new THREE.Vector3(x, z, -y);
const quatToThree = ([w, x, y, z]) => new THREE.Quaternion(x, z, -y, w);

async function post(path, body = {}) {
  const reply = await fetch(path, { method: 'POST', body: JSON.stringify(body) });
  if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
  return reply.json();
}

// the run, checkpoint and test results, for the race card and the graphs
export async function fetchInfo() {
  const reply = await fetch('/live/info');
  if (!reply.ok) throw new Error(`/live/info: ${reply.status}`);
  return reply.json();
}

export async function createLive() {
  const poses = []; // one per sim step received, t counts steps
  const results = []; // how each race ended, for last and mean
  let received = 0;
  let requested = 0;
  let clock = 0; // in sim steps
  let waiting = false;
  let shownGates = null;

  async function request(steps) {
    waiting = true;
    requested += steps;
    try {
      const reply = await post('/live/step', { steps });
      for (const f of reply.frames) {
        if (f.cut) results.push(f.cut); // the race before, stopped by the settings
        if (f.end) results.push(f.end);
        poses.push({
          t: ++received,
          race: f.race,
          position: toThree(f.p),
          quaternion: quatToThree(f.q),
          actions: f.a,
          life: f.life,
          spin: f.spin,
          settings: f.settings,
          seconds: f.t, // into the race
          passed: f.passed,
          gates: JSON.stringify(f.gates), // to spot changes
          gateList: f.gates.map((g) => ({
            position: toThree(g.c),
            direction: toThree(g.d).normalize(),
            across: toThree(g.a).normalize(),
          })),
        });
      }
      if (poses.length > KEEP) poses.splice(0, poses.length - KEEP);
    } catch (e) {
      received = requested; // skip it rather than stall
      console.error('live step failed', e);
    } finally {
      waiting = false;
    }
  }

  // last finished race and the mean over finished ones. Races cut short by a settings change
  // don't count. Every race adds exactly one result, so results[i] is race i's
  function record(race) {
    const done = results.slice(0, race).filter((r) => r.why !== 'restarted');
    const last = done.at(-1);
    return {
      last: last ? { gates: last.gates, crashed: last.why !== 'timeout', why: last.why.replace('_', ' ') } : null,
      mean: done.length ? done.reduce((s, r) => s + r.gates, 0) / done.length : null,
    };
  }

  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const actions = [0, 0, 0, 0];
  const life = [1, 1, 1, 1];

  const live = {
    current: null,
    changed: false, // main.js rebuilds the gates when this is set
    race: null, // { number, seconds, passed, settings, last, mean } for the race card

    // { wear, rate, seconds }. The server starts a new race with them
    configure(settings) {
      return post('/live/settings', settings);
    },

    step(dt) {
      clock = Math.min(clock + dt * HZ, received + DELAY + 3); // don't run away if the server stalls
      const due = Math.floor(clock) - requested;
      if (!waiting && due >= 1) request(Math.min(due, MAX_ASK));

      // the two poses either side of the draw time
      const t = clock - DELAY;
      let i = poses.length - 1;
      while (i > 0 && poses[i - 1].t > t) i--;
      const b = poses[i];
      const a = poses[Math.max(i - 1, 0)];
      let f = b.t === a.t ? 1 : THREE.MathUtils.clamp((t - a.t) / (b.t - a.t), 0, 1);
      if (a.race !== b.race) f = f < 1 ? 0 : 1; // new race, the drone teleported, so no blending

      const at = f < 1 ? a : b;
      if (at.gates !== shownGates) {
        shownGates = at.gates;
        live.current = { gates: at.gateList, settings: at.settings };
        live.changed = true;
      }
      if (live.race?.number !== at.race + 1) live.race = { number: at.race + 1, ...record(at.race) };
      Object.assign(live.race, { seconds: at.seconds, passed: at.passed, settings: at.settings });

      position.lerpVectors(a.position, b.position, f);
      quaternion.slerpQuaternions(a.quaternion, b.quaternion, f);
      for (let m = 0; m < 4; m++) {
        actions[m] = a.actions[m] + (b.actions[m] - a.actions[m]) * f;
        life[m] = a.life[m] + (b.life[m] - a.life[m]) * f;
      }
      const spin = a.spin + (b.spin - a.spin) * f;
      return { position, quaternion, actions, life, spin, nextGate: 0 };
    },
  };

  // have a few steps in hand before the first frame, so the camera starts behind the drone
  // instead of at the origin, and the first gates are known
  await request(MAX_ASK);
  clock = received;
  live.step(0);
  return live;
}
