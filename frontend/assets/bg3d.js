/* GPU-lightweight 3D Purple + Emerald Constellation & Rotating Civic Wireframe (<800 triangles) */
window.ChallanKarta3D = (() => {
  let rafId = null;
  let pausedByUser = localStorage.getItem('ck_pause_3d') === '1';
  let renderer = null;
  let scene = null;
  let camera = null;
  let ptsMat = null;
  let lineMat = null;
  let torusMat = null;
  let icoMat = null;
  let canvasEl = null;

  function isMotionBlocked() {
    const lowMemory = navigator.deviceMemory && navigator.deviceMemory <= 2;
    const lowCores = navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 2;
    const osReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const userReduced = localStorage.getItem('ck_reduce_motion') === '1';
    return Boolean(lowMemory || lowCores || osReduced || userReduced);
  }

  function applyPalette(theme) {
    if (!ptsMat || !lineMat || !torusMat || !icoMat) return;
    const isLight = theme === 'light';
    ptsMat.color.setHex(isLight ? 0x7c3aed : 0xc084fc);
    lineMat.color.setHex(isLight ? 0x059669 : 0xa855f7);
    torusMat.color.setHex(isLight ? 0x6d28d9 : 0x10b981);
    icoMat.color.setHex(isLight ? 0x10b981 : 0x34d399);
    lineMat.opacity = isLight ? 0.16 : 0.20;
  }

  function init(canvasId) {
    canvasEl = document.getElementById(canvasId);
    if (!canvasEl || typeof THREE === 'undefined') return;

    if (isMotionBlocked()) {
      canvasEl.style.display = 'none';
      return;
    }

    canvasEl.style.display = 'block';
    renderer = new THREE.WebGLRenderer({ canvas: canvasEl, alpha: true, antialias: false, powerPreference: 'low-power' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(window.innerWidth, window.innerHeight);

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(58, window.innerWidth / window.innerHeight, 1, 1200);
    camera.position.z = 270;

    // 1. Particle constellation (purple & emerald glow)
    const COUNT = window.innerWidth < 768 ? 34 : 62;
    const positions = new Float32Array(COUNT * 3);
    const velocities = [];
    for (let i = 0; i < COUNT; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 420;
      positions[i * 3 + 1] = (Math.random() - 0.5) * 260;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 140;
      velocities.push({
        x: (Math.random() - 0.5) * 0.22,
        y: (Math.random() - 0.5) * 0.22,
        z: (Math.random() - 0.5) * 0.10,
      });
    }

    const ptsGeo = new THREE.BufferGeometry();
    ptsGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    ptsMat = new THREE.PointsMaterial({ color: 0xc084fc, size: 3.4, transparent: true, opacity: 0.72 });
    const points = new THREE.Points(ptsGeo, ptsMat);
    scene.add(points);

    const linePositions = new Float32Array(COUNT * COUNT * 6);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
    lineMat = new THREE.LineBasicMaterial({ color: 0xa855f7, transparent: true, opacity: 0.20 });
    const lines = new THREE.LineSegments(lineGeo, lineMat);
    scene.add(lines);

    // 2. Subtle floating 3D civic wireframe geometry (<300 triangles)
    const icoGeo = new THREE.IcosahedronGeometry(52, 1);
    icoMat = new THREE.MeshBasicMaterial({ color: 0x34d399, wireframe: true, transparent: true, opacity: 0.14 });
    const ico = new THREE.Mesh(icoGeo, icoMat);
    ico.position.set(115, 42, -70);
    scene.add(ico);

    const torusGeo = new THREE.TorusGeometry(46, 1.2, 8, 28);
    torusMat = new THREE.MeshBasicMaterial({ color: 0x10b981, wireframe: true, transparent: true, opacity: 0.16 });
    const torus = new THREE.Mesh(torusGeo, torusMat);
    torus.position.set(-125, -48, -60);
    scene.add(torus);

    applyPalette(localStorage.getItem('ck_theme') || 'dark');

    // Subtle pointer parallax
    let targetCamX = 0;
    let targetCamY = 0;
    window.addEventListener('pointermove', (e) => {
      if (pausedByUser || isMotionBlocked()) return;
      targetCamX = ((e.clientX / window.innerWidth) - 0.5) * 16;
      targetCamY = -((e.clientY / window.innerHeight) - 0.5) * 12;
    }, { passive: true });

    function stepFrame() {
      let lineVertexCount = 0;
      for (let i = 0; i < COUNT; i++) {
        const idx = i * 3;
        positions[idx] += velocities[i].x;
        positions[idx + 1] += velocities[i].y;
        positions[idx + 2] += velocities[i].z;

        if (Math.abs(positions[idx]) > 220) velocities[i].x *= -1;
        if (Math.abs(positions[idx + 1]) > 140) velocities[i].y *= -1;
        if (Math.abs(positions[idx + 2]) > 80) velocities[i].z *= -1;

        for (let j = i + 1; j < COUNT; j++) {
          const jdx = j * 3;
          const dx = positions[idx] - positions[jdx];
          const dy = positions[idx + 1] - positions[jdx + 1];
          const dz = positions[idx + 2] - positions[jdx + 2];
          if (dx * dx + dy * dy + dz * dz < 6800) {
            const base = lineVertexCount * 3;
            linePositions[base] = positions[idx];
            linePositions[base + 1] = positions[idx + 1];
            linePositions[base + 2] = positions[idx + 2];
            linePositions[base + 3] = positions[jdx];
            linePositions[base + 4] = positions[jdx + 1];
            linePositions[base + 5] = positions[jdx + 2];
            lineVertexCount += 2;
          }
        }
      }
      ptsGeo.attributes.position.needsUpdate = true;
      lineGeo.setDrawRange(0, lineVertexCount);
      lineGeo.attributes.position.needsUpdate = true;

      ico.rotation.y += 0.0022;
      ico.rotation.x += 0.0012;
      torus.rotation.x += 0.0028;
      torus.rotation.z -= 0.0018;

      camera.position.x += (targetCamX - camera.position.x) * 0.03;
      camera.position.y += (targetCamY - camera.position.y) * 0.03;
      camera.lookAt(0, 0, 0);

      renderer.render(scene, camera);
    }

    function loop() {
      if (pausedByUser || isMotionBlocked()) {
        rafId = null;
        return;
      }
      rafId = requestAnimationFrame(loop);
      stepFrame();
    }

    // Render one static frame even if paused so background looks rich
    stepFrame();
    if (!pausedByUser) loop();

    window.addEventListener('resize', () => {
      if (!renderer || !camera) return;
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
      if (pausedByUser) renderer.render(scene, camera);
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden && rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && !pausedByUser && !isMotionBlocked() && !rafId) {
        loop();
      }
    });

    window.ChallanKarta3D._loop = loop;
  }

  function setPaused(val) {
    pausedByUser = Boolean(val);
    localStorage.setItem('ck_pause_3d', pausedByUser ? '1' : '0');
    if (pausedByUser && rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!pausedByUser && !isMotionBlocked() && !rafId && window.ChallanKarta3D._loop) {
      window.ChallanKarta3D._loop();
    }
  }

  function isPaused() {
    return pausedByUser || isMotionBlocked();
  }

  return { init, setPaused, isPaused, applyPalette, isMotionBlocked };
})();

window.initChallanKarta3D = function (canvasId) {
  window.ChallanKarta3D.init(canvasId);
};
