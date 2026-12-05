/* Local, dependency-free WebGL point viewer. No network APIs or model inference. */
(() => {
  'use strict';
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const projectionScale = (aspect, fit) => [fit / Math.max(1, aspect), fit * Math.min(1, aspect)];
  const basis = (az, el) => {
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    return {right: [-sa, ca, 0], up: [-se * ca, -se * sa, ce], eye: [ce * ca, ce * sa, se]};
  };
  const decode = (encoded) => {
    const raw = atob(encoded), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return bytes;
  };
  const decodeScene = (meta, payload) => {
    if (!payload || payload.id !== meta.id) throw new Error('Scene data do not match the selected scene.');
    const bytes = decode(payload.xyz);
    if (bytes.length !== meta.points * 12 || payload.colors.length !== 4) throw new Error('Incomplete scene data.');
    const positions = new Float32Array(meta.points * 3);
    const view = new DataView(bytes.buffer);
    for (let i = 0; i < positions.length; i++) {
      positions[i] = view.getFloat32(i * 4, true);
      if (!Number.isFinite(positions[i])) throw new Error('Invalid point coordinates.');
    }
    const colors = payload.colors.map(decode);
    if (colors.some(color => color.length !== meta.points * 3)) throw new Error('Incomplete point colors.');
    return {positions, colors};
  };
  // Exposed pure functions allow offline tests without a graphics context.
  window.SPT_VIEWER_MATH = {basis, clamp, decodeScene, projectionScale};
  const canvas = document.getElementById('scene-canvas');
  if (!canvas) return;
  const $ = id => document.getElementById(id);
  const manifest = window.SPT_SCENE_MANIFEST;
  const stage = $('scene-stage'), poster = $('scene-poster'), message = $('viewer-message');
  const sceneSelect = $('scene-select'), rotate = $('rotate-scene');
  const levelButtons = [...document.querySelectorAll('[data-level]')];
  const levelCounts = [...document.querySelectorAll('[data-level-count]')];
  const controlIds = ['rotate-scene', 'reset-scene', 'top-scene', 'zoom-in', 'zoom-out',
    'partition-color', 'original-color', 'point-size', 'cut-height'];
  const fmt = value => value.toLocaleString('en-US');
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
  let meta, scene, gl, program, positionBuffer, colorBuffer, attrib, uniform;
  let level = 0, useRGB = false, ready = false, lost = false, requestId = 0;
  let azimuth = -55 * Math.PI / 180, elevation = 55 * Math.PI / 180, zoom = 1;
  let rotating = !motionPreference.matches, visible = true, dirty = true, raf = 0, lastTime = 0;
  const pending = new Map(), decoded = new Map(), pointers = new Map();

  const vertexSource = `
    attribute vec3 position;
    attribute vec3 color;
    uniform vec3 cameraRight;
    uniform vec3 cameraUp;
    uniform vec3 cameraEye;
    uniform vec2 scale;
    uniform float depthScale;
    uniform float pointSize;
    varying mediump vec3 vColor;
    varying mediump float vHeight;
    void main() {
      gl_Position = vec4(dot(position, cameraRight) * scale.x,
                         dot(position, cameraUp) * scale.y,
                         -dot(position, cameraEye) * depthScale, 1.0);
      gl_PointSize = pointSize;
      vColor = color;
      vHeight = position.z;
    }`;
  const fragmentSource = `
    precision mediump float;
    varying mediump vec3 vColor;
    varying mediump float vHeight;
    uniform float cutHeight;
    void main() {
      vec2 p = gl_PointCoord - vec2(0.5);
      if (dot(p, p) > 0.25 || vHeight > cutHeight) discard;
      gl_FragColor = vec4(vColor, 1.0);
    }`;

  function initializeGL() {
    gl = canvas.getContext('webgl', {alpha: false, antialias: true, preserveDrawingBuffer: false});
    if (!gl) throw new Error('WebGL is unavailable in this browser. A static RGB preview is shown.');
    const shaders = [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]].map(([type, source]) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('The graphics driver could not compile the viewer.');
      return shader;
    });
    program = gl.createProgram();
    shaders.forEach(shader => gl.attachShader(program, shader));
    gl.linkProgram(program);
    shaders.forEach(shader => gl.deleteShader(shader));
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('The graphics driver could not start the viewer.');
    gl.useProgram(program);
    attrib = {position: gl.getAttribLocation(program, 'position'), color: gl.getAttribLocation(program, 'color')};
    uniform = Object.fromEntries(['cameraRight', 'cameraUp', 'cameraEye', 'scale', 'depthScale', 'pointSize', 'cutHeight']
      .map(name => [name, gl.getUniformLocation(program, name)]));
    positionBuffer = gl.createBuffer();
    colorBuffer = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(245 / 255, 248 / 255, 250 / 255, 1);
  }

  function setControls(enabled) {
    controlIds.forEach(id => { $(id).disabled = !enabled; });
    levelButtons.forEach(button => { button.disabled = !enabled; });
    // L0 always uses RGB; color choice becomes meaningful at L1–L3.
    $('partition-color').disabled = !enabled || level === 0;
    $('original-color').disabled = !enabled || level === 0;
  }

  function updateLabels() {
    if (!meta) return;
    levelButtons.forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.level) === level)));
    levelCounts.forEach(node => { node.textContent = fmt(meta.counts[Number(node.dataset.levelCount)]); });
    $('region-total').textContent = fmt(meta.counts[level]);
    $('region-unit').textContent = level === 0 ? 'input points' : level === 3 ? 'superpoints / scene tokens' : 'superpoints';
    $('compression-readout').textContent = level === 0 ? 'Before hierarchical grouping' :
      `${(meta.counts[0] / meta.counts[level]).toFixed(1)}× fewer regions than input points`;
    const rgb = useRGB || level === 0;
    $('scene-layer-label').textContent = level === 0 ? 'Original · RGB' : `L${level} · ${rgb ? 'original RGB' : 'superpoint colors'}`;
    $('partition-color').setAttribute('aria-pressed', String(!rgb));
    $('original-color').setAttribute('aria-pressed', String(rgb));
    const notes = [
      'Explore how the input point cloud is organized into increasingly coarse superpoints by switching from the original RGB view to L1, L2, or L3.',
      'L1 groups input points into fine superpoints that reveal local structure across object surfaces.',
      'L2 merges superpoints from L1 into larger regions, which you can compare from the same camera viewpoint.',
      'Each L3 superpoint becomes a scene token after the scene encoder combines its regional features with information from neighboring regions.'
    ];
    $('level-explanation').textContent = notes[level] + (level > 0 && useRGB ? ' Original RGB reveals the scene’s appearance without changing the selected partition or its count.' : '');
    canvas.setAttribute('aria-label', `${meta.id}, ${level === 0 ? 'original input' : 'level ' + level}, ${fmt(meta.counts[level])} ${level === 0 ? 'points' : 'superpoints'}. Drag or use arrow keys to rotate. Plus and minus zoom. Home resets.`);
    rotate.setAttribute('aria-pressed', String(rotating));
    rotate.textContent = rotating ? 'Pause rotation' : 'Auto-rotate';
    setControls(ready);
  }

  function invalidate() {
    dirty = true;
    if (!raf && ready && visible && !document.hidden) raf = requestAnimationFrame(draw);
  }

  function updateColors() {
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, scene.colors[level === 0 || useRGB ? 0 : level], gl.STATIC_DRAW);
    invalidate();
  }

  function uploadScene() {
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, scene.positions, gl.STATIC_DRAW);
    updateColors();
  }

  function draw(time) {
    raf = 0;
    if (!ready || lost || !visible || document.hidden) { lastTime = 0; return; }
    if (rotating && lastTime) azimuth += Math.min((time - lastTime) / 1000, .05) * .12;
    lastTime = time;
    if (dirty || rotating) {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(stage.clientWidth * ratio));
      const height = Math.max(1, Math.round(stage.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program);
      const camera = basis(azimuth, elevation);
      const radius = Math.hypot(...meta.bounds[1]) || 1;
      const aspect = width / height, fit = zoom * .88 / radius;
      gl.uniform3fv(uniform.cameraRight, camera.right);
      gl.uniform3fv(uniform.cameraUp, camera.up);
      gl.uniform3fv(uniform.cameraEye, camera.eye);
      gl.uniform2f(uniform.scale, ...projectionScale(aspect, fit));
      gl.uniform1f(uniform.depthScale, 1 / (radius * 3));
      const pointRange = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
      gl.uniform1f(uniform.pointSize, clamp(Number($('point-size').value) * ratio, pointRange[0], pointRange[1]));
      const cut = Number($('cut-height').value) / 100;
      gl.uniform1f(uniform.cutHeight, meta.bounds[0][2] + (meta.bounds[1][2] - meta.bounds[0][2]) * cut + .0001);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.enableVertexAttribArray(attrib.position);
      gl.vertexAttribPointer(attrib.position, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
      gl.enableVertexAttribArray(attrib.color);
      gl.vertexAttribPointer(attrib.color, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.drawArrays(gl.POINTS, 0, meta.points);
      dirty = false;
    }
    if (rotating) raf = requestAnimationFrame(draw);
  }

  function resetView() {
    azimuth = -55 * Math.PI / 180; elevation = 55 * Math.PI / 180; zoom = 1;
    $('cut-height').value = 100; $('cut-label').textContent = 'Off';
    invalidate();
  }

  function pause() { rotating = false; lastTime = 0; updateLabels(); invalidate(); }
  function changeZoom(factor) { zoom = clamp(zoom * factor, .45, 5); invalidate(); }

  function loadData(next) {
    if (decoded.has(next.id)) return Promise.resolve(decoded.get(next.id));
    if (pending.has(next.id)) return pending.get(next.id);
    const promise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      const timer = setTimeout(() => finish(new Error('Scene loading timed out. Select the scene again to retry.')), 45000);
      let settled = false;
      function finish(error) {
        if (settled) return;
        settled = true; clearTimeout(timer); script.remove();
        if (error) { reject(error); return; }
        try {
          const result = decodeScene(next, window.SPT_SCENE_DATA?.[next.id]);
          decoded.set(next.id, result);
          delete window.SPT_SCENE_DATA[next.id];
          resolve(result);
        } catch (error) { reject(error); }
      }
      script.onload = () => finish();
      script.onerror = () => finish(new Error('Scene data could not be opened. Keep the assets folder beside index.html, then select a scene to retry.'));
      script.src = next.file;
      document.head.append(script);
    });
    pending.set(next.id, promise);
    promise.catch(() => pending.delete(next.id));
    return promise;
  }

  async function selectScene(id) {
    const next = manifest.find(item => item.id === id);
    if (!next) return;
    const version = ++requestId;
    ready = false; pointers.clear();
    meta = next;
    poster.src = next.preview;
    poster.hidden = false; canvas.hidden = true;
    message.hidden = false;
    message.textContent = `Loading ${fmt(next.points)} points · ${(next.downloadBytes / 1e6).toFixed(1)} MB…`;
    level = 0; updateLabels();
    try {
      const result = await loadData(next);
      if (version !== requestId) return;
      scene = result;
      if (lost) throw new Error('The graphics context was interrupted. Reload the page to restore the interactive view.');
      uploadScene();
      resetView();
      ready = true;
      canvas.hidden = false; poster.hidden = true; message.hidden = true;
      lastTime = 0; updateLabels(); invalidate();
    } catch (error) {
      if (version !== requestId) return;
      ready = false; setControls(false);
      message.textContent = error.message;
      $('scene-layer-label').textContent = 'Static RGB preview';
    }
  }

  try {
    if (!Array.isArray(manifest) || !manifest.length) throw new Error('Scene metadata are missing. Keep the assets folder beside this page.');
    initializeGL();
  } catch (error) {
    message.textContent = error.message;
    sceneSelect.disabled = true;
    $('scene-layer-label').textContent = 'Static RGB preview';
    return;
  }

  sceneSelect.addEventListener('change', () => selectScene(sceneSelect.value));
  levelButtons.forEach(button => button.addEventListener('click', () => {
    if (!ready) return;
    level = Number(button.dataset.level);
    updateLabels(); updateColors(); // Deliberately does not touch the camera.
  }));
  $('partition-color').addEventListener('click', () => { useRGB = false; updateLabels(); updateColors(); });
  $('original-color').addEventListener('click', () => { useRGB = true; updateLabels(); updateColors(); });
  rotate.addEventListener('click', () => { rotating = !rotating; lastTime = 0; updateLabels(); invalidate(); });
  $('reset-scene').addEventListener('click', resetView);
  $('top-scene').addEventListener('click', () => { pause(); elevation = Math.PI / 2; invalidate(); });
  $('zoom-in').addEventListener('click', () => changeZoom(1.18));
  $('zoom-out').addEventListener('click', () => changeZoom(1 / 1.18));
  $('point-size').addEventListener('input', invalidate);
  $('cut-height').addEventListener('input', () => {
    $('cut-label').textContent = $('cut-height').value === '100' ? 'Off' : `${$('cut-height').value}%`;
    invalidate();
  });
  canvas.addEventListener('pointerdown', event => {
    if (!ready || event.button > 0) return;
    canvas.focus({preventScroll: true});
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, [event.clientX, event.clientY]); pause();
  });
  canvas.addEventListener('pointermove', event => {
    if (!ready || !pointers.has(event.pointerId)) return;
    const previous = pointers.get(event.pointerId), next = [event.clientX, event.clientY];
    if (pointers.size === 2) {
      const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1];
      const oldDistance = Math.hypot(previous[0] - other[0], previous[1] - other[1]);
      const newDistance = Math.hypot(next[0] - other[0], next[1] - other[1]);
      if (oldDistance > 1 && newDistance > 1) changeZoom(newDistance / oldDistance);
    } else if (pointers.size === 1) {
      azimuth -= (next[0] - previous[0]) * .007;
      elevation = clamp(elevation + (next[1] - previous[1]) * .007, -.25, Math.PI / 2);
    }
    pointers.set(event.pointerId, next); invalidate();
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(type => canvas.addEventListener(type, event => pointers.delete(event.pointerId)));
  canvas.addEventListener('wheel', event => {
    // Page scrolling stays normal until the visitor explicitly focuses the viewer.
    if (!ready || document.activeElement !== canvas) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? stage.clientHeight : 1);
    changeZoom(Math.exp(clamp(-delta * .001, -.3, .3)));
  }, {passive: false});
  canvas.addEventListener('keydown', event => {
    if (!ready) return;
    const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', 'Home'];
    if (!keys.includes(event.key)) return;
    event.preventDefault(); pause();
    if (event.key === 'ArrowLeft') azimuth += .12;
    if (event.key === 'ArrowRight') azimuth -= .12;
    if (event.key === 'ArrowUp') elevation = clamp(elevation + .1, -.25, Math.PI / 2);
    if (event.key === 'ArrowDown') elevation = clamp(elevation - .1, -.25, Math.PI / 2);
    if (event.key === '+' || event.key === '=') changeZoom(1.12);
    if (event.key === '-') changeZoom(1 / 1.12);
    if (event.key === 'Home') resetView();
    invalidate();
  });
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault(); lost = true; ready = false;
    poster.hidden = false; canvas.hidden = true; message.hidden = false;
    level = 0; updateLabels();
    $('scene-layer-label').textContent = 'Static RGB preview';
    message.textContent = 'The graphics context was interrupted. Reload this page to restore the interactive view.';
    sceneSelect.disabled = true;
  });
  if ('IntersectionObserver' in window) new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting; lastTime = 0; invalidate();
  }).observe(stage);
  if ('ResizeObserver' in window) new ResizeObserver(invalidate).observe(stage);
  window.addEventListener('resize', invalidate);
  document.addEventListener('visibilitychange', () => { lastTime = 0; invalidate(); });
  motionPreference.addEventListener?.('change', event => { if (event.matches) pause(); });
  selectScene(sceneSelect.value);
})();
