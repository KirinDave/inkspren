import * as THREE from 'three';

export function buildPagoda() {
  const g = new THREE.Group();
  const matBody = new THREE.MeshStandardMaterial({ color: 0xf3e6cf, roughness: 0.85 });
  const matRoof = new THREE.MeshStandardMaterial({ color: 0x1f4d5a, roughness: 0.45, metalness: 0.25 });
  const matTrim = new THREE.MeshStandardMaterial({ color: 0xc9a227, roughness: 0.35, metalness: 0.7 });
  const matRock = new THREE.MeshStandardMaterial({ color: 0x5a4a3d, roughness: 1, flatShading: true });
  const matWindow = new THREE.MeshStandardMaterial({ color: 0x2a1c10, emissive: 0xffb45e, emissiveIntensity: 0.4 });

  // Floating rock base
  const rock = new THREE.Mesh(new THREE.ConeGeometry(3.2, 4.5, 7), matRock);
  rock.rotation.x = Math.PI; rock.position.y = -2.2; rock.castShadow = rock.receiveShadow = true; g.add(rock);
  const base = new THREE.Mesh(new THREE.CylinderGeometry(2.7, 3.0, 0.6, 8), matRock);
  base.position.y = 0.3; base.castShadow = base.receiveShadow = true; g.add(base);

  // Grass cap
  const grass = new THREE.Mesh(new THREE.CylinderGeometry(2.75, 2.75, 0.18, 24),
    new THREE.MeshStandardMaterial({ color: 0x4d7a3a, roughness: 0.9 }));
  grass.position.y = 0.68; grass.receiveShadow = true; g.add(grass);

  // Pagoda tiers
  const tiers = 4;
  let y = 0.77;
  const tierData = [];
  for (let i = 0; i < tiers; i++) {
    const scale = 1 - i * 0.18;
    const bodyH = 1.5;
    const body = new THREE.Mesh(new THREE.CylinderGeometry(1.55 * scale, 1.7 * scale, bodyH, 8), matBody);
    body.position.y = y + bodyH / 2; body.castShadow = body.receiveShadow = true; g.add(body);

    // windows
    for (let w = 0; w < 4; w++) {
      const ang = (w / 4) * Math.PI * 2 + Math.PI / 4;
      const win = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.55, 0.08), matWindow);
      const r = 1.62 * scale;
      win.position.set(Math.cos(ang) * r, y + bodyH * 0.5, Math.sin(ang) * r);
      win.lookAt(Math.cos(ang) * 10, y + bodyH * 0.5, Math.sin(ang) * 10);
      g.add(win);
    }

    // roof: flared cone
    const roof = new THREE.Mesh(new THREE.ConeGeometry(2.15 * scale, 0.85, 8), matRoof);
    roof.position.y = y + bodyH + 0.42; roof.castShadow = true; g.add(roof);
    // gold trim ring under roof
    const trim = new THREE.Mesh(new THREE.TorusGeometry(1.95 * scale, 0.06, 8, 24), matTrim);
    trim.rotation.x = Math.PI / 2; trim.position.y = y + bodyH + 0.06; g.add(trim);

    y += bodyH + 0.85;
    tierData.push({ y, scale });
  }

  // Spire
  const spireBase = y;
  const spire = new THREE.Mesh(new THREE.ConeGeometry(0.28, 1.6, 8), matTrim);
  spire.position.y = spireBase + 0.8; spire.castShadow = true; g.add(spire);
  const orb = new THREE.Mesh(new THREE.SphereGeometry(0.22, 16, 16), matTrim);
  orb.position.y = spireBase + 1.7; g.add(orb);

  // Lanterns hanging around base
  const lanternMat = new THREE.MeshStandardMaterial({ color: 0xff6b4a, emissive: 0xff3b1f, emissiveIntensity: 0.6, roughness: 0.5 });
  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2;
    const lantern = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 10), lanternMat);
    lantern.scale.y = 1.35;
    lantern.position.set(Math.cos(ang) * 2.9, 0.9, Math.sin(ang) * 2.9);
    g.add(lantern);
  }

  // Small trees on the grass cap
  const treeMat = new THREE.MeshStandardMaterial({ color: 0x2f5d2a, roughness: 0.9 });
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4a3524, roughness: 1 });
  for (let i = 0; i < 3; i++) {
    const ang = 0.6 + i * 2.1;
    const r = 2.2;
    const tx = Math.cos(ang) * r, tz = Math.sin(ang) * r;
    const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.09, 0.5, 6), trunkMat);
    trunk.position.set(tx, 0.95, tz); g.add(trunk);
    const leaves = new THREE.Mesh(new THREE.ConeGeometry(0.42, 0.9, 7), treeMat);
    leaves.position.set(tx, 1.45, tz); leaves.castShadow = true; g.add(leaves);
  }

  return { group: g, matWindow, lanternMat };
}
