"""3D Earth globe for the demo: spins, then flies and zooms in to the guess.

Rendered with globe.gl (three.js) inside an <iframe srcdoc>, so it works as the
value of a plain gr.HTML component in Gradio 5 and 6 without custom JS hooks.
"""
import html
import json

_CDN = "https://cdn.jsdelivr.net/npm"
_IMG = f"{_CDN}/three-globe@2.41.12/example/img"

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #000;
               font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  #globe { position: absolute; inset: 0; }
  #hud { position: absolute; left: 14px; bottom: 14px; color: #fff; pointer-events: none;
         text-shadow: 0 1px 4px #000; max-width: 70%; opacity: 0; transition: opacity .8s; }
  #hud.show { opacity: 1; }
  #hud .place { font-size: 18px; font-weight: 600; }
  #hud .coords { font-size: 13px; opacity: .8; margin-top: 2px; }
  #status { position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
            color: #cfe3ff; font-size: 13px; white-space: nowrap; letter-spacing: .04em; text-shadow: 0 1px 4px #000; }
  #replay { position: absolute; right: 12px; bottom: 12px; display: none;
            background: rgba(20,30,50,.75); color: #fff; border: 1px solid rgba(255,255,255,.3);
            border-radius: 8px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  #replay:hover { background: rgba(40,60,100,.9); }
  #err { position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
         color: #ccc; font-size: 14px; text-align: center; padding: 20px; }
</style>
<script src="__CDN__/globe.gl@2.41.4/dist/globe.gl.min.js"></script>
</head><body>
<div id="globe"></div>
<div id="status"></div>
<div id="hud"><div class="place"></div><div class="coords"></div></div>
<button id="replay">&#8635; Replay</button>
<div id="err">The 3D globe needs WebGL and internet access to load.<br>The coordinates and Google Maps link above still work.</div>
<script type="module">
import * as THREE from "__CDN__/three@0.174.0/build/three.module.min.js";
const DATA = __DATA__;
const CLOUDS = "__CDN__/globe.gl@2.41.4/example/clouds/clouds.png";
const IMG = "__IMG__";
const el = document.getElementById('globe');
const hud = document.getElementById('hud');
const statusEl = document.getElementById('status');
const replayBtn = document.getElementById('replay');

if (typeof Globe === 'undefined') {
  document.getElementById('err').style.display = 'flex';
} else {
    let globeReady = false, startShow = null;
  const world = Globe()(el)
    .onGlobeReady(() => { globeReady = true; if (startShow) startShow(); })
    .globeImageUrl(IMG + '/earth-blue-marble.jpg')
    .bumpImageUrl(IMG + '/earth-topology.png')
    .backgroundImageUrl(IMG + '/night-sky.png')
    .showAtmosphere(true)
    .atmosphereColor('#8cc8ff')
    .atmosphereAltitude(0.22)
    .width(el.clientWidth).height(el.clientHeight);

  // --- Photo-real look: terrain relief, shiny oceans, brighter sunlight, clouds ---
  const mat = world.globeMaterial();
  mat.bumpScale = 12;
  const loader = new THREE.TextureLoader();
  loader.load(IMG + '/earth-water.png', tex => {
    mat.specularMap = tex;
    mat.specular = new THREE.Color('#2c3a4d');
    mat.shininess = 25;
    mat.needsUpdate = true;
  });
  // Keep the sun just above-left of the camera so the side you look at is always daylit.
  const sun = world.lights().find(l => l.type === 'DirectionalLight');
  world.lights().forEach(l => { if (l.type === 'AmbientLight') l.intensity = 1.1; });
  if (sun) sun.intensity = 2.4;
  const up = new THREE.Vector3(0, 1, 0);
  (function followSun() {
    if (sun) {
      const cam = world.camera().position;
      const side = new THREE.Vector3().crossVectors(up, cam).normalize().multiplyScalar(-0.35 * cam.length());
      sun.position.copy(cam).add(side).add(new THREE.Vector3(0, 0.25 * cam.length(), 0));
    }
    requestAnimationFrame(followSun);
  })();
  loader.load(CLOUDS, tex => {
    const clouds = new THREE.Mesh(
      new THREE.SphereGeometry(world.getGlobeRadius() * 1.006, 75, 75),
      new THREE.MeshPhongMaterial({ map: tex, transparent: true, opacity: 0.85, depthWrite: false })
    );
    world.scene().add(clouds);
    (function drift() {
      clouds.rotation.y += 0.008 * Math.PI / 180;
      // Thin the clouds as the camera comes close, so the target stays visible.
      const alt = world.pointOfView().altitude;
      clouds.material.opacity = Math.max(0.15, Math.min(0.85, (alt - 0.3) * 0.9));
      requestAnimationFrame(drift);
    })();
  });

  window.addEventListener('resize', () => world.width(el.clientWidth).height(el.clientHeight));

  const ctl = world.controls();
  ctl.enableDamping = true;
  ctl.autoRotate = true;
  ctl.autoRotateSpeed = 0.6;

  const T = DATA.target;
  const esc = t => String(t).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const timers = [];

  if (!T) {
    // Idle state before any prediction: a slowly turning Earth.
    world.pointOfView({ lat: 20, lng: 78, altitude: 2.4 }, 0);
    statusEl.textContent = DATA.message || 'Upload a photo to locate it on the globe';
  } else {
    const cells = DATA.cells || [];
    const maxP = Math.max(...cells.map(c => c.p), 1e-6);

    // Top candidate cells as glowing columns, height scaled by probability.
    // The other top cells are small orange columns; the guess gets a 3D pin (below).
    const pins = cells;
    world.pointsData(pins)
      .pointLat('lat').pointLng('lng')
      .pointColor(c => c.guess ? '#ff3b3b' : 'rgba(255,170,40,0.9)')
      .pointAltitude(c => c.guess ? 0.04 : 0.01 + 0.06 * c.p / maxP)
      .pointRadius(c => c.guess ? 0.22 : 0.12)
      .pointLabel(c => c.guess ? `<b>${esc(T.place)}</b>`
                               : `<b>Candidate cell</b><br>${(100 * c.p).toFixed(1)}%`);

    // The guess: pulsing rings + a pin label.
    world.ringsData([T])
      .ringLat('lat').ringLng('lng')
      .ringColor(() => t => `rgba(255,60,60,${1 - t})`)
      .ringMaxRadius(4).ringPropagationSpeed(2.5).ringRepeatPeriod(900);

    // --- 3D pin: a glossy red map pin standing on the surface, with a light beam ---
    // three-globe orients each object so its local +Z axis points straight out of the surface.
    const pin = new THREE.Group();
    const needleGeo = new THREE.ConeGeometry(0.55, 3.6, 24);
    needleGeo.rotateX(-Math.PI / 2);      // tip now points down into the Earth
    needleGeo.translate(0, 0, 1.8);       // tip touches the ground
    const red = new THREE.MeshPhongMaterial({ color: '#e8262b', emissive: '#5a0000', shininess: 80, specular: '#ffffff' });
    pin.add(new THREE.Mesh(needleGeo, red));
    const head = new THREE.Mesh(new THREE.SphereGeometry(1.3, 32, 32), red);
    head.position.z = 4.6;
    pin.add(head);
    const shine = new THREE.Mesh(new THREE.SphereGeometry(0.38, 16, 16),
                                 new THREE.MeshBasicMaterial({ color: '#ffffff' }));
    shine.position.set(-0.45, 0.45, 5.2);
    pin.add(shine);
    const beamGeo = new THREE.CylinderGeometry(0.25, 0.9, 40, 24, 1, true);
    beamGeo.rotateX(Math.PI / 2);
    beamGeo.translate(0, 0, 20);
    const beam = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({
      color: '#ff5a4a', transparent: true, opacity: 0.35, side: THREE.DoubleSide,
      depthWrite: false, blending: THREE.AdditiveBlending }));

    const holder = new THREE.Group();     // positioned on the globe by globe.gl
    holder.add(beam);
    holder.add(pin);
    world.objectsData([T]).objectLat('lat').objectLng('lng').objectAltitude(0)
         .objectFacesSurface(true).objectThreeObject(() => holder);

    // Pin grows when far away (so you can spot it while spinning), drops in and bounces on arrival.
    let dropStart = null;
    (function animatePin(now) {
      const alt = world.pointOfView().altitude;
      const scale = Math.min(4, 0.55 + alt * 1.0);
      let lift = 0;
      if (dropStart !== null) {
        const t = (now - dropStart) / 900;
        lift = t < 1 ? 14 * Math.pow(1 - t, 2) * Math.abs(Math.cos(t * Math.PI * 2.5)) : 0;
      }
      pin.scale.setScalar(scale);
      pin.position.z = lift;
      // Beam is a long light column seen from space; it fades out as the camera comes close.
      const beamFade = Math.max(0, Math.min(1, (alt - 0.9) / 0.8));
      beam.visible = beamFade > 0.01;
      beam.scale.set(scale, scale, scale * 0.6);
      beam.material.opacity = beamFade * (0.3 + 0.12 * Math.sin(now / 300));
      requestAnimationFrame(animatePin);
    })(performance.now());

    hud.querySelector('.place').textContent = '\\u{1F4CD} ' + T.place;
    hud.querySelector('.coords').textContent =
      `${T.lat.toFixed(4)}, ${T.lng.toFixed(4)}`;

    async function fly() {
      replayBtn.style.display = 'none';
      hud.classList.remove('show');
      statusEl.textContent = 'Searching the globe\\u2026';

      // 1. Start far out on the opposite side of the planet and spin fast.
      world.pointOfView({ lat: 15, lng: T.lng + 180, altitude: 3.2 }, 0);
      ctl.autoRotate = true;
      ctl.autoRotateSpeed = 18;
      await sleep(2200);

      // 2. Stop spinning and swing round to face the guess.
      ctl.autoRotate = false;
      statusEl.textContent = 'Found it';
      world.pointOfView({ lat: T.lat, lng: T.lng, altitude: 2.2 }, 1800);
      await sleep(1900);
      dropStart = performance.now();    // pin drops onto the spot

      // 3. Zoom in on the spot.
      // Stop a little south of the spot so the pin is seen standing up, at an angle.
      const viewLat = Math.max(-85, Math.min(85, T.lat - DATA.tilt));
      world.pointOfView({ lat: viewLat, lng: T.lng, altitude: DATA.zoom }, 2600);
      await sleep(2700);
            // If the browser paused the animation (tab in background), jump to the final view.
      world.pointOfView({ lat: viewLat, lng: T.lng, altitude: DATA.zoom }, 0);

      statusEl.textContent = '';
      hud.classList.add('show');
      replayBtn.style.display = 'block';
    }

    replayBtn.addEventListener('click', fly);
        // Start only once the Earth picture has loaded (slow on some connections).
    statusEl.textContent = 'Loading the globe\\u2026';
    startShow = () => setTimeout(fly, 400);
    if (globeReady) startShow();
  }
}
</script>
</body></html>
"""


def globe_html(lat=None, lon=None, place="", cells=None, height=520, zoom=0.45, tilt=2.5, message=None):
    """Return an <iframe> holding the globe.

    lat/lon: the guess (None shows an idle spinning Earth).
    cells: optional list of dicts {lat, lng, p} for the candidate cells.
    zoom: final camera altitude in globe radii (smaller = closer).
    tilt: degrees south of the spot the camera stops at, so the 3D pin is seen from an angle.
    """
    target = None if lat is None else {"lat": float(lat), "lng": float(lon), "place": place}
    data = {"target": target, "cells": cells or [], "zoom": float(zoom), "tilt": float(tilt), "message": message}
    # Escape "</" so data can never close the <script> tag early.
    data_js = json.dumps(data).replace("</", "<\\/")
    page = (_PAGE.replace("__CDN__", _CDN).replace("__IMG__", _IMG)
                 .replace("__DATA__", data_js))
    return (f'<iframe srcdoc="{html.escape(page, quote=True)}" '
            f'style="width:100%;height:{int(height)}px;border:0;border-radius:12px;'
            f'background:#000;display:block" allow="fullscreen" loading="eager"></iframe>')
