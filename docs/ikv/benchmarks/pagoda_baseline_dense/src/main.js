import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { buildPagoda } from './pagoda.js';

const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x87a5c4, 30, 90);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 300);
camera.position.set(9, 6, 11);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.target.set(0, 3, 0);
controls.minDistance = 5;
controls.maxDistance = 30;
controls.maxPolarAngle = Math.PI * 0.55;

// Lights
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -12; sun.shadow.camera.right = 12;
sun.shadow.camera.top = 12; sun.shadow.camera.bottom = -12;
sun.shadow.camera.far = 80;
scene.add(sun);
scene.add(sun.target);

const hemi = new THREE.HemisphereLight(0xbfd6ff, 0x3a2f28, 0.7);
scene.add(hemi);
const moon = new THREE.DirectionalLight(0x8fa8ff, 0.0);
scene.add(moon);
const ambient = new THREE.AmbientLight(0xffffff, 0.15);
scene.add(ambient);

// Sky dome (gradient via shader)
const skyGeo = new THREE.SphereGeometry(120, 32, 16);
const skyMat = new THREE.ShaderMaterial({
  side: THREE.BackSide,
  depthWrite: false,
  uniforms: {
    topColor: { value: new THREE.Color(0x2a4d8f) },
    bottomColor: { value: new THREE.Color(0xf7c98b) },
    offset: { value: 20 },
    exponent: { value: 0.9 },
  },
  vertexShader: `varying vec3 vWorld; void main(){ vWorld = (modelMatrix * vec4(position,1.0)).xyz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
  fragmentShader: `uniform vec3 topColor; uniform vec3 bottomColor; uniform float offset; uniform float exponent; varying vec3 vWorld;
    void main(){ float h = normalize(vWorld + vec3(0.0, offset, 0.0)).y; float t = pow(max(h, 0.0), exponent); gl_FragColor = vec4(mix(bottomColor, topColor, t), 1.0); }`,
});
scene.add(new THREE.Mesh(skyGeo, skyMat));

// Stars
const starCount = 900;
const starPos = new Float32Array(starCount * 3);
for (let i = 0; i < starCount; i++) {
  const theta = Math.random() * Math.PI * 2;
  const phi = Math.acos(Math.random() * 0.9);
  const r = 110;
  starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
  starPos[i * 3 + 1] = r * Math.cos(phi) + 5;
  starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
}
const starGeo = new THREE.BufferGeometry();
starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
const starMat = new THREE.PointsMaterial({ color: 0xffffff, size: 0.55, sizeAttenuation: true, transparent: true, opacity: 0 });
scene.add(new THREE.Points(starGeo, starMat));

// Sun & moon discs
const sunDisc = new THREE.Mesh(new THREE.SphereGeometry(4, 24, 24), new THREE.MeshBasicMaterial({ color: 0xffe9a8 }));
const moonDisc = new THREE.Mesh(new THREE.SphereGeometry(2.6, 24, 24), new THREE.MeshBasicMaterial({ color: 0xe8ecff }));
scene.add(sunDisc, moonDisc);

// Clouds (soft billboard blobs)
const cloudMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, transparent: true, opacity: 0.85, flatShading: true });
const clouds = [];
for (let i = 0; i < 7; i++) {
  const c = new THREE.Group();
  const n = 3 + Math.floor(Math.random() * 3);
  for (let j = 0; j < n; j++) {
    const s = new THREE.Mesh(new THREE.IcosahedronGeometry(1.2 + Math.random() * 1.4, 0), cloudMat);
    s.position.set((j - n / 2) * 1.6 + Math.random(), Math.random() * 0.5, Math.random() * 1.2 - 0.6);
    s.scale.y = 0.55;
    c.add(s);
  }
  const ang = Math.random() * Math.PI * 2;
  const r = 18 + Math.random() * 14;
  c.position.set(Math.cos(ang) * r, 6 + Math.random() * 7, Math.sin(ang) * r);
  c.userData.speed = 0.15 + Math.random() * 0.2;
  c.userData.ang = ang; c.userData.r = r;
  scene.add(c); clouds.push(c);
}

// Pagoda
const { group: pagoda, matWindow, lanternMat } = buildPagoda();
scene.add(pagoda);

// Fireflies / petals particles
const pCount = 120;
const pPos = new Float32Array(pCount * 3);
const pSeed = [];
for (let i = 0; i < pCount; i++) {
  const ang = Math.random() * Math.PI * 2;
  const r = 3 + Math.random() * 6;
  pPos[i * 3] = Math.cos(ang) * r;
  pPos[i * 3 + 1] = Math.random() * 8 - 1;
  pPos[i * 3 + 2] = Math.sin(ang) * r;
  pSeed.push(Math.random() * Math.PI * 2);
}
const pGeo = new THREE.BufferGeometry();
pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
const pMat = new THREE.PointsMaterial({ color: 0xffd98a, size: 0.14, transparent: true, opacity: 0.9, depthWrite: false });
const particles = new THREE.Points(pGeo, pMat);
scene.add(particles);

// Day/night cycle
const DAY_LENGTH = 60; // seconds
const skyTopDay = new THREE.Color(0x2a4d8f), skyBotDay = new THREE.Color(0xf7c98b);
const skyTopNight = new THREE.Color(0x050914), skyBotNight = new THREE.Color(0x1a2340);
const skyTopDusk = new THREE.Color(0x3a2a5e), skyBotDusk = new THREE.Color(0xff7a4d);
const fogDay = new THREE.Color(0x87a5c4), fogNight = new THREE.Color(0x0a0f1e);

function lerpColor(a, b, t, out) { return out.copy(a).lerp(b, t); }

const clock = new THREE.Clock();
const tmpColor = new THREE.Color();

function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  const t = clock.elapsedTime;

  // cycle phase 0..1 (0 = noon, 0.5 = midnight)
  const phase = (t / DAY_LENGTH) % 1;
  const sunAngle = phase * Math.PI * 2;
  const sunElev = Math.sin(sunAngle); // 1 at noon, -1 at midnight
  const dayness = THREE.MathUtils.clamp((sunElev + 0.25) / 0.5, 0, 1); // smooth day factor
  const duskness = Math.max(0, 1 - Math.abs(sunElev) * 3); // peaks at horizon

  // Sun position
  const sunR = 60;
  sun.position.set(Math.cos(sunAngle) * sunR, Math.sin(sunAngle) * sunR, 20);
  sunDisc.position.copy(sun.position).multiplyScalar(1.8);
  moon.position.set(-Math.cos(sunAngle) * sunR, -Math.sin(sunAngle) * sunR, -20);
  moonDisc.position.copy(moon.position).multiplyScalar(1.8);

  // Light intensities
  sun.intensity = 2.4 * dayness;
  sun.color.setHSL(0.12 - 0.06 * (1 - dayness), 0.5, 0.6 + 0.2 * dayness);
  moon.intensity = 0.55 * (1 - dayness);
  hemi.intensity = 0.25 + 0.55 * dayness;
  ambient.intensity = 0.08 + 0.12 * dayness;

  // Sky colors: day -> dusk -> night
  const top = tmpColor.copy(skyTopDay).lerp(skyTopNight, 1 - dayness);
  if (duskness > 0) top.lerp(skyTopDusk, duskness * 0.6);
  skyMat.uniforms.topColor.value.copy(top);
  const bot = tmpColor.copy(skyBotDay).lerp(skyBotNight, 1 - dayness);
  if (duskness > 0) bot.lerp(skyBotDusk, duskness * 0.7);
  skyMat.uniforms.bottomColor.value.copy(bot);

  scene.fog.color.copy(fogDay).lerp(fogNight, 1 - dayness);
  starMat.opacity = 1 - dayness;
  sunDisc.material.color.setHSL(0.11, 0.7, 0.55 + 0.3 * dayness);
  moonDisc.material.color.setScalar(0.75 + 0.2 * (1 - dayness));

  // Pagoda glow at night
  matWindow.emissiveIntensity = 0.15 + 2.2 * (1 - dayness);
  lanternMat.emissiveIntensity = 0.3 + 2.0 * (1 - dayness);
  pMat.opacity = 0.25 + 0.75 * (1 - dayness);

  // Floating motion
  pagoda.position.y = Math.sin(t * 0.6) * 0.35;
  pagoda.rotation.y = Math.sin(t * 0.15) * 0.08;

  // Clouds drift
  for (const c of clouds) {
    c.userData.ang += dt * c.userData.speed * 0.05;
    c.position.x = Math.cos(c.userData.ang) * c.userData.r;
    c.position.z = Math.sin(c.userData.ang) * c.userData.r;
    cloudMat.opacity = 0.35 + 0.5 * dayness;
  }

  // Particles float upward
  const pos = pGeo.attributes.position.array;
  for (let i = 0; i < pCount; i++) {
    pos[i * 3 + 1] += dt * 0.35;
    pos[i * 3] += Math.sin(t * 0.8 + pSeed[i]) * dt * 0.25;
    if (pos[i * 3 + 1] > 8) pos[i * 3 + 1] = -1;
  }
  pGeo.attributes.position.needsUpdate = true;

  controls.update();
  renderer.render(scene, camera);
}
animate();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
