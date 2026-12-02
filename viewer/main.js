import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { BOX_SIZE, buildArena } from './arena.js';
import { createScriptedFlight } from './scripted.js';
import { buildDrone } from './drone.js';
import { drawLineChart } from './charts.js';
import { buildGate } from './gates.js';
import { createMotorGauges } from './gauges.js';
import { createLive, fetchInfo } from './live.js';

const MAX_DT = 0.05; // s, so the drone doesn't jump ahead after the tab was hidden

const stage = document.getElementById('stage');
stage.replaceChildren(); // removes the "didn't start" message

// renderer
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.VSMShadowMap;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
stage.appendChild(renderer.domElement);

// scene
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe4e6e9); // --bg in index.html
// room reflections, without them the metal and clearcoat just look flat grey
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
scene.environmentIntensity = 0.25; // tuned with the lights in arena.js
scene.add(buildArena());

// ?live: a trained policy flying for real (python -m racing.live runs/<run> serves this),
// otherwise the scripted loop
const live = new URLSearchParams(location.search).has('live');
const flight = live ? await createLive() : createScriptedFlight();
const $ = (id) => document.getElementById(id);
const gauges = createMotorGauges(document.body);
let gates = [];

function setGates(list) {
  scene.remove(...gates);
  gates = list.map((g) => buildGate(g.position, g.direction, g.across));
  scene.add(...gates);
}
setGates(live ? flight.current.gates : flight.gates);

const drone = buildDrone();
scene.add(drone.root);

// camera
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 120);
const controls = new OrbitControls(camera, renderer.domElement);
controls.minDistance = 0.3;
controls.maxDistance = 45;

const up = new THREE.Vector3(0, 1, 0);
const heading = new THREE.Vector3();
const moved = new THREE.Vector3();

function showFlight(state) {
  if (flight.changed) {
    // live: a gate was passed or a new race started
    setGates(flight.current.gates);
    flight.changed = false;
  }
  if (live) showRace(flight.race);
  gauges.update(state.actions, state.life, state.spin);
  drone.root.position.copy(state.position);
  drone.root.quaternion.copy(state.quaternion);
  // only the next 2 gates are shown, so it's obvious which one is next. Live only ever has those
  // two; the scripted loop has them all and wraps round to gate 0
  const after = (state.nextGate + 1) % gates.length;
  gates.forEach((gate, i) => {
    gate.visible = live || i === state.nextGate || i === after;
  });
}

// tracking cam starts 2.2 m behind the drone (along the heading, ignoring tilt) and 0.8 m up
function behindDrone() {
  heading.set(1, 0, 0).applyQuaternion(drone.root.quaternion);
  heading.y = 0;
  heading.normalize();
  return new THREE.Vector3().addScaledVector(heading, -2.2).addScaledVector(up, 0.8);
}

// free cam starts looking at the middle of the box from a high corner, far enough back that the
// whole box fits (its corners sit BOX_SIZE * sqrt(3) / 2 from the middle)
const boxMiddle = new THREE.Vector3(0, BOX_SIZE / 2, 0);
function wholeBox() {
  const radius = (BOX_SIZE * Math.sqrt(3)) / 2;
  const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
  const fit = Math.min(halfFov, Math.atan(Math.tan(halfFov) * camera.aspect)); // narrower side
  return new THREE.Vector3(1, 0.75, 1.3).normalize().multiplyScalar((radius / Math.sin(fit)) * 1.05);
}

// race card, live only. Last and mean only count races that ran until the end or crashed
function showRace(r) {
  const s = r.settings;
  $('race-number').textContent = r.number;
  $('race-gates').textContent = r.passed;
  $('race-clock').textContent = `${r.seconds.toFixed(1)} / ${s.seconds} s`;
  $('race-progress').style.width = `${Math.min(100, (100 * r.seconds) / s.seconds)}%`;
  $('race-last').textContent = r.last ? `${r.last.gates}${r.last.crashed ? ', crashed' : ''}` : '–';
  $('race-last').title = r.last?.crashed ? `hit the ${r.last.why}` : '';
  $('race-mean').textContent = r.mean === null ? '–' : r.mean.toFixed(1);
  $('race-wear').textContent = s.wear ? `on, ${Number(s.rate).toFixed(3)}` : 'off';
}

// training graphs, live only: the run's test results, with the checkpoint that's flying marked.
// Fetched again every minute, so a run that's still training keeps growing
async function showTraining() {
  let info;
  try {
    info = await fetchInfo();
  } catch (e) {
    console.error(e);
    return;
  }
  const name = info.checkpoint.replace(/\.pt$/, '');
  $('run').textContent = info.run.replace(/^\d{4}-\d\d-\d\d_\d{4}_/, ''); // runs/<date>_<time>_<name>
  $('run').title = info.run;
  $('checkpoint').textContent = name;
  const t = info.training;
  if (!t) return;
  $('training').hidden = false;
  const last = t.update.length - 1;
  $('training-span').textContent = `${t.hours[last].toFixed(1)} h, ${t.update[last].toLocaleString()} updates`;
  const marker = { update: info.iteration, label: name };
  const common = { x: t.hours, updates: t.update, marker };
  drawLineChart($('chart-gates'), {
    ...common,
    y: t.gates,
    max: Math.max(10, Math.ceil(Math.max(...t.gates) / 10) * 10),
    format: (v) => `${v.toFixed(1)} gates`,
    title: 'Gates per test race over training',
  });
  drawLineChart($('chart-crashed'), {
    ...common,
    y: t.crashed,
    max: 100,
    unit: '%',
    format: (v) => `${v.toFixed(1)}% crashed`,
    title: 'Share of test races that crashed over training',
  });
}

// settings, live only. Changes wait in a draft until Apply, which starts one new race with them
function setUpSettings() {
  const panel = $('settings');
  const button = $('settings-button');
  const seconds = $('seconds');
  const rate = $('rate');
  const wear = $('wear');
  let draft = null;

  const show = () => {
    const now = flight.current.settings;
    seconds.value = draft.seconds;
    document.querySelector('output[for="seconds"]').textContent = `${draft.seconds} s`;
    wear.setAttribute('aria-checked', String(draft.wear));
    rate.value = draft.rate;
    rate.disabled = !draft.wear;
    $('rate-row').style.opacity = draft.wear ? 1 : 0.45;
    document.querySelector('output[for="rate"]').textContent = draft.rate.toFixed(3);
    document.querySelector('[data-default="seconds"]').disabled = draft.seconds === now.default_seconds;
    document.querySelector('[data-default="rate"]').disabled = !draft.wear || draft.rate === now.default_rate;
    $('settings-apply').disabled = draft.seconds === now.seconds && draft.wear === now.wear && draft.rate === now.rate;
  };
  const open = (yes) => {
    if (yes) {
      const { seconds, wear, rate } = flight.current.settings;
      draft = { seconds, wear, rate };
      show();
    }
    panel.hidden = !yes;
    button.setAttribute('aria-expanded', String(yes));
  };

  button.addEventListener('click', () => open(panel.hidden));
  addEventListener('keydown', (e) => e.key === 'Escape' && open(false));
  seconds.addEventListener('input', () => { draft.seconds = Number(seconds.value); show(); });
  rate.addEventListener('input', () => { draft.rate = Number(rate.value); show(); });
  wear.addEventListener('click', () => { draft.wear = !draft.wear; show(); });
  document.querySelector('[data-default="seconds"]').addEventListener('click', () => {
    draft.seconds = flight.current.settings.default_seconds;
    show();
  });
  document.querySelector('[data-default="rate"]').addEventListener('click', () => {
    draft.rate = flight.current.settings.default_rate;
    show();
  });
  $('settings-cancel').addEventListener('click', () => open(false));
  $('settings-apply').addEventListener('click', async () => {
    await flight.configure(draft);
    open(false);
  });
}

if (live) {
  for (const e of document.querySelectorAll('[data-live]')) e.hidden = false;
  setUpSettings();
  showTraining();
  setInterval(showTraining, 60_000);
  $('training-toggle').addEventListener('click', (e) => {
    const closed = $('training').classList.toggle('closed');
    e.currentTarget.setAttribute('aria-expanded', String(!closed));
    e.currentTarget.setAttribute('aria-label', closed ? 'Show training graphs' : 'Hide training graphs');
  });
}

// camera buttons. Each mode remembers where you left it: tracking as an offset from the drone,
// free as a fixed spot
let cameraMode = 'tracking';
let trackingOffset = null;
let freeView = null;
for (const button of document.querySelectorAll('[data-camera]')) {
  button.addEventListener('click', () => {
    const mode = button.dataset.camera;
    if (mode === cameraMode) return;
    if (mode === 'free') {
      trackingOffset = camera.position.clone().sub(controls.target);
      freeView ??= { position: wholeBox().add(boxMiddle), target: boxMiddle.clone() };
      camera.position.copy(freeView.position);
      controls.target.copy(freeView.target);
    } else {
      freeView = { position: camera.position.clone(), target: controls.target.clone() };
      controls.target.copy(drone.root.position);
      camera.position.copy(drone.root.position).add(trackingOffset);
    }
    controls.update();
    cameraMode = mode;
    for (const other of document.querySelectorAll('[data-camera]')) {
      other.setAttribute('aria-pressed', String(other === button));
    }
  });
}

// tracking keeps your orbit and moves it along with the drone. Free doesn't move on its own
function moveCamera(previous, current) {
  if (cameraMode === 'tracking') {
    moved.subVectors(current, previous);
    camera.position.add(moved);
    controls.target.add(moved);
  }
  controls.update();
}

function resize() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(stage);
resize();

// start with the camera already behind the drone
showFlight(flight.step(0));
camera.position.copy(drone.root.position).add(behindDrone());
controls.target.copy(drone.root.position);
controls.update();

// frame loop. dt only comes from the loop's own timestamps, mixing in performance.now() gave a
// negative first step
const previous = new THREE.Vector3();
let lastTime = null;
function frame(time) {
  const dt = lastTime === null ? 0 : Math.min((time - lastTime) / 1000, MAX_DT);
  lastTime = time;
  previous.copy(drone.root.position);
  showFlight(flight.step(dt));
  drone.spinProps(dt);
  moveCamera(previous, drone.root.position);
  renderer.render(scene, camera);
}
// three.js stops calling the loop for good if it throws once, so log and keep going
renderer.setAnimationLoop((time) => {
  try {
    frame(time);
  } catch (e) {
    console.error(e);
  }
});
