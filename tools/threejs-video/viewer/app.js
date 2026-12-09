/* ============================================================================
 * 水动力仿真粒子 · Three.js 三维点云渲染
 *
 * 数据格式（result*.dat）：Tab 分隔 4 列、无表头
 *     x        y        z        标量值
 * 第 4 列作为颜色映射变量（Tecplot 里通常是 V4，例如速度/压力/浓度）。
 *
 * 坐标映射：three.js 用 Y 轴向上，数据用 Z 轴向上
 *     数据 (x, y, z)  ->  场景 (X = x, Y = z, Z = y)
 * 因此 V1 = X、V2 = Z、V3 = Y，与视频里的三根坐标轴一致。
 * ========================================================================== */
(function () {
  'use strict';

  /* ============================== 1. 色标 ============================== */

  var CMAPS = {
    /* Tecplot 风格彩虹：深蓝 -> 蓝 -> 青 -> 绿 -> 黄 -> 橙 -> 红 -> 深红 */
    rainbow: [
      [0.00, 35, 45, 185], [0.08, 0, 80, 235], [0.17, 0, 150, 250],
      [0.26, 0, 205, 230], [0.34, 25, 210, 110], [0.44, 40, 200, 35],
      [0.56, 130, 215, 20], [0.66, 235, 220, 10], [0.78, 250, 160, 0],
      [0.88, 235, 70, 0], [1.00, 150, 0, 0]
    ],
    turbo: [
      [0.00, 48, 18, 59], [0.13, 68, 90, 205], [0.25, 62, 155, 254],
      [0.38, 24, 214, 183], [0.50, 75, 247, 111], [0.63, 169, 251, 41],
      [0.75, 249, 206, 59], [0.88, 248, 129, 38], [1.00, 122, 4, 3]
    ],
    jet: [
      [0.000, 0, 0, 128], [0.111, 0, 0, 255], [0.340, 0, 255, 255],
      [0.500, 0, 255, 0], [0.660, 255, 255, 0], [0.889, 255, 0, 0],
      [1.000, 128, 0, 0]
    ],
    viridis: [
      [0.00, 68, 1, 84], [0.25, 59, 82, 139], [0.50, 33, 145, 140],
      [0.75, 94, 201, 98], [1.00, 253, 231, 37]
    ],
    coolwarm: [
      [0.00, 59, 76, 192], [0.50, 221, 221, 221], [1.00, 180, 4, 38]
    ],
    gray: [
      [0.00, 45, 45, 45], [1.00, 245, 245, 245]
    ],
    /* light-at-zero / grey solid: value -0.5 (solid) -> neutral grey,
       0 (stagnant water) -> light blue, 3 m/s -> red. */
    light: [
      [0.00, 170, 176, 184], [0.08, 170, 176, 184],
      [0.18, 190, 228, 255], [0.32, 80, 200, 250],
      [0.48, 40, 200, 120], [0.64, 235, 220, 50],
      [0.80, 250, 150, 40], [1.00, 200, 20, 20]
    ],
    /* cutaway: the same water ramp as "light", but solid (-0.5) is a darker
       slate so the retained far walls read as a background, not as water. */
    cut: [
      [0.00, 88, 94, 104], [0.10, 112, 118, 129],
      [0.14, 170, 210, 238], [0.18, 190, 228, 255],
      [0.32, 80, 200, 250], [0.48, 40, 200, 120],
      [0.64, 235, 220, 50], [0.80, 250, 150, 40],
      [1.00, 200, 20, 20]
    ],
    /* 0-based water ramp for type-coloured solids: 0 m/s -> deep navy,
       then saturated blue -> cyan -> green -> yellow -> red (no pale-blue
       wash in between).  Solids are drawn in a fixed grey by the shader. */
    /* plain linear-RGB blend: sky blue (0) -> pure red (0.5) -> pure yellow (1),
       interpolated in RGB, as requested for comparison. */
    water0: [
      [0.00, 0, 174, 255], [0.50, 255, 0, 0], [1.00, 255, 255, 0]
    ]
  };

  function buildLut(name, reverse) {
    var stops = CMAPS[name] || CMAPS.rainbow;
    var N = 256;
    var lut = new Uint8Array(N * 4);
    for (var i = 0; i < N; i++) {
      var t = i / (N - 1);
      if (reverse) t = 1 - t;
      var k = 0;
      while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      var a = stops[k], b = stops[k + 1];
      var f = (t - a[0]) / Math.max(b[0] - a[0], 1e-9);
      f = Math.min(1, Math.max(0, f));
      lut[i * 4 + 0] = Math.round(a[1] + (b[1] - a[1]) * f);
      lut[i * 4 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
      lut[i * 4 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
      lut[i * 4 + 3] = 255;
    }
    return lut;
  }

  function cssGradient(name, reverse) {
    var stops = CMAPS[name] || CMAPS.rainbow;
    var parts = [];
    for (var i = 0; i < stops.length; i++) {
      var t = reverse ? 1 - stops[i][0] : stops[i][0];
      parts.push('rgb(' + stops[i][1] + ',' + stops[i][2] + ',' + stops[i][3] + ') ' +
        (t * 100).toFixed(1) + '%');
    }
    parts.sort(function (p, q) { return parseFloat(p.split(' ').pop()) - parseFloat(q.split(' ').pop()); });
    return 'linear-gradient(to top, ' + parts.join(', ') + ')';
  }

  /* ============================== 2. 工具 ============================== */

  var $ = function (id) { return document.getElementById(id); };
  var clamp = function (v, a, b) { return Math.min(b, Math.max(a, v)); };

  function fmt(v) {
    var a = Math.abs(v);
    if (a >= 1000) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 0.1) return v.toFixed(2);
    if (a === 0) return '0';
    return v.toPrecision(3);
  }

  function niceStep(range, target) {
    var raw = range / Math.max(target, 1);
    var p = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
    var c = raw / p;
    var m = c < 1.5 ? 1 : c < 3 ? 2 : c < 7 ? 5 : 10;
    return m * p;
  }

  function ticksFor(min, max, target) {
    var step = niceStep(max - min, target);
    var out = [];
    var start = Math.ceil(min / step) * step;
    for (var v = start; v <= max + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return { step: step, values: out };
  }

  var toastTimer = null;
  function toast(msg) {
    var el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.classList.remove('show'); }, 1800);
  }

  /* ============================== 3. 数据解析 ============================== */

  /* 解析一个 .dat 文本，返回 { n, pos(Float32Array 3n), val(Float32Array n), min, max }
     reusePos：网格固定时复用第一帧的坐标，省内存（908k 点 × 34 帧约 350 MB） */
  function parseDat(text, reusePos) {
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);   // 去掉 BOM
    var lines = text.indexOf('\r') >= 0 ? text.split(/\r\n|\r|\n/) : text.split('\n');
    var m = lines.length;
    var reuse = reusePos && reusePos.length === m * 3;
    var pos = reuse ? null : new Float32Array(m * 3);
    var val = new Float32Array(m);
    var k = 0, vmin = Infinity, vmax = -Infinity;
    for (var i = 0; i < m; i++) {
      var ln = lines[i];
      if (!ln) continue;
      var p = ln.split('\t');
      if (p.length < 3) p = ln.trim().split(/[\s,;]+/);
      if (p.length < 3) continue;
      var x = +p[0], y = +p[1], z = +p[2];
      if (!isFinite(x) || !isFinite(y) || !isFinite(z)) continue;
      var v = p.length > 3 ? +p[3] : 0;
      if (!isFinite(v)) v = 0;
      if (!reuse) { pos[k * 3] = x; pos[k * 3 + 1] = y; pos[k * 3 + 2] = z; }
      val[k] = v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
      k++;
    }
    if (k === 0) throw new Error('文件里没有可用的数据行');
    var val2 = val.subarray(0, k);
    var pq = percentiles(val2, k);
    return {
      n: k,
      nFluid: k,
      pos: reuse ? reusePos : pos.subarray(0, k * 3),
      posShared: !!reuse,
      val: val2,
      min: vmin,
      max: vmax,
      pLo: pq.lo,
      pHi: pq.hi
    };
  }

  /* 分位数（抽样后排序，避免整份数据排序） */
  function percentiles(val, n) {
    var step = Math.max(1, Math.floor(n / 40000));
    var arr = [];
    for (var i = 0; i < n; i += step) arr.push(val[i]);
    arr.sort(function (a, b) { return a - b; });
    function q(p) {
      var idx = (arr.length - 1) * p;
      var lo = Math.floor(idx), hi = Math.ceil(idx);
      return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo);
    }
    return { lo: q(0.01), hi: q(0.99) };
  }

  /* ============================== 4. 全局状态 ============================== */

  var state = {
    frames: [],          // [{n,pos,val,min,max}]
    n: 0,
    frame: 0,
    playing: true,
    fps: 6,
    cmap: 'rainbow',
    reverse: false,
    rangeMode: 'frame',
    vmin: 0, vmax: 1, vminSet: false, vmaxSet: false,
    size: 4.0, sizeSet: false,
    labX: 'V1', labY: 'V2', labZ: 'V3', labV: 'V4',   // ?ax=x(m),y(m),z(m)&val=p
    mul: 1,              // 压力测试：点云复制倍数（仅 ?mul=N 时生效）
    maxFrames: 400,      // ?maxframes=N：一次最多加载多少帧（默认 400，长序列要加大）
    dyn: 0,              // 压力测试：加载几帧用于动态切换（?dyn=K，配合 mul）
    poslive: false,      // ?poslive=1：每帧都用自己的坐标（默认复用首帧，省内存）
    box: null,           // ?box=x0,y0,z0,x1,y1,z1：把边框钉在给定计算域上
    autoRotate: true,
    cam: { theta: 3.62, phi: 1.26, radius: 6, target: new THREE.Vector3() },
    bounds: null
  };

  /* ============================== 5. 场景 ============================== */

  var canvas = $('view');
  var renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0xffffff, 1);

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(35, 1, 0.01, 500);

  var axesGroup = new THREE.Group();     // 边框 / 网格 / 刻度 / 文字
  var cloud = null;                      // 点云

  function makeTextSprite(text, opts) {
    opts = opts || {};
    var fontPx = 64;
    var font = (opts.bold ? 'bold ' : '') + fontPx + 'px "Microsoft YaHei", "Arial", sans-serif';
    var c = document.createElement('canvas');
    var g = c.getContext('2d');
    g.font = font;
    var w = Math.ceil(g.measureText(text).width) + 16;
    var h = fontPx + 16;
    c.width = w; c.height = h;
    g = c.getContext('2d');
    g.font = font;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillStyle = opts.color || '#111';
    g.fillText(text, w / 2, h / 2 + 2);

    var tex = new THREE.CanvasTexture(c);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;

    var mat = new THREE.SpriteMaterial({
      map: tex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: true
    });
    var sp = new THREE.Sprite(mat);
    var worldH = opts.height || 0.05;
    sp.scale.set(worldH * (w / h), worldH, 1);
    sp.renderOrder = 1000;
    return sp;
  }

  /* 清理上一次的坐标轴对象 */
  function clearAxes() {
    while (axesGroup.children.length) {
      var o = axesGroup.children.pop();
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        if (o.material.map) o.material.map.dispose();
        o.material.dispose();
      }
    }
  }

  function buildAxes(b) {
    clearAxes();
    // b: {x0,x1,y0,y1,z0,z1}（数据坐标）
    var dx = b.x1 - b.x0, dy = b.y1 - b.y0, dz = b.z1 - b.z0;
    var S = Math.max(dx, dy, dz);

    /* ---- 半透明长方体（灰色玻璃墙） ---- */
    var boxGeo = new THREE.BoxGeometry(dx, dz, dy);
    var boxMat = new THREE.MeshBasicMaterial({
      color: 0xb5bcc4, transparent: true, opacity: 0.26,
      side: THREE.DoubleSide, depthWrite: false
    });
    var box = new THREE.Mesh(boxGeo, boxMat);
    box.position.set((b.x0 + b.x1) / 2, (b.z0 + b.z1) / 2, (b.y0 + b.y1) / 2);
    box.renderOrder = -20;
    axesGroup.add(box);

    /* ---- 黑色外框 ---- */
    var edge = new THREE.LineSegments(
      new THREE.EdgesGeometry(boxGeo),
      new THREE.LineBasicMaterial({ color: 0x1b1b1b, transparent: true, opacity: 0.90 })
    );
    edge.position.copy(box.position);
    edge.renderOrder = 900;
    axesGroup.add(edge);

    /* ---- 面上的网格线 ---- */
    var gridPts = [];
    var tx = ticksFor(b.x0, b.x1, 6).values;
    var ty = ticksFor(b.y0, b.y1, 4).values;
    var tz = ticksFor(b.z0, b.z1, 3).values;
    var i, v;

    function seg(x1, y1, z1, x2, y2, z2) {
      gridPts.push(x1, y1, z1, x2, y2, z2);
    }
    // 竖直面（沿 V1 的两个侧面）：竖线 + 横线
    for (i = 0; i < tx.length; i++) {
      v = tx[i];
      seg(v, b.z0, b.y1, v, b.z1, b.y1);
      seg(v, b.z0, b.y0, v, b.z1, b.y0);
    }
    for (i = 0; i < tz.length; i++) {
      v = tz[i];
      seg(b.x0, v, b.y1, b.x1, v, b.y1);
      seg(b.x0, v, b.y0, b.x1, v, b.y0);
    }
    // 端面（沿 V2 的两端面）
    for (i = 0; i < ty.length; i++) {
      v = ty[i];
      seg(b.x0, b.z0, v, b.x0, b.z1, v);
      seg(b.x1, b.z0, v, b.x1, b.z1, v);
    }
    for (i = 0; i < tz.length; i++) {
      v = tz[i];
      seg(b.x0, v, b.y0, b.x0, v, b.y1);
      seg(b.x1, v, b.y0, b.x1, v, b.y1);
    }
    // 地面
    for (i = 0; i < tx.length; i++) {
      v = tx[i];
      seg(v, b.z0, b.y0, v, b.z0, b.y1);
    }
    for (i = 0; i < ty.length; i++) {
      v = ty[i];
      seg(b.x0, b.z0, v, b.x1, b.z0, v);
    }

    var gGeo = new THREE.BufferGeometry();
    gGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridPts, 3));
    var grid = new THREE.LineSegments(gGeo, new THREE.LineBasicMaterial({
      color: 0x8d9aa8, transparent: true, opacity: 0.45
    }));
    grid.renderOrder = -10;
    axesGroup.add(grid);

    /* ---- 刻度数字 ----
       摆放参照视频里的 Tecplot 视角：
       V1 刻度在靠近相机的前下棱（y0），V2/V3 刻度在左端面（x1）。 */
    var tickH = S * 0.024;
    var titleH = S * 0.040;
    var yNear = b.y0;   // 相机所在的深度侧

    for (i = 0; i < tx.length; i++) {
      v = tx[i];
      var sx = makeTextSprite(String(+v.toFixed(2)), { height: tickH });
      sx.position.set(v, b.z0 - tickH * 0.75, yNear - tickH * 0.55);
      axesGroup.add(sx);
    }
    for (i = 0; i < ty.length; i++) {
      v = ty[i];
      var sy = makeTextSprite(String(+v.toFixed(2)), { height: tickH });
      sy.position.set(b.x1 + tickH * 1.5, b.z0 - tickH * 0.75, v);
      axesGroup.add(sy);
    }
    for (i = 0; i < tz.length; i++) {
      v = tz[i];
      var sz = makeTextSprite(String(+v.toFixed(2)), { height: tickH });
      sz.position.set(b.x1 + tickH * 1.7, v, yNear - tickH * 0.5);
      axesGroup.add(sz);
    }

    /* ---- 轴标题 ---- */
    var t1 = makeTextSprite(state.labX, { height: titleH, bold: true });
    t1.position.set((b.x0 + b.x1) / 2 + titleH * 2.2, b.z0 - titleH * 1.6, yNear - titleH * 0.6);
    axesGroup.add(t1);

    var t2 = makeTextSprite(state.labY, { height: titleH, bold: true });
    t2.position.set(b.x1 + titleH * 5.6, b.z0 - titleH * 2.4, (b.y0 + b.y1) / 2);
    axesGroup.add(t2);

    var t3 = makeTextSprite(state.labZ, { height: titleH, bold: true });
    t3.position.set(b.x1 + titleH * 2.8, (b.z0 + b.z1) / 2, yNear - titleH * 0.4);
    axesGroup.add(t3);
  }

  /* ============================== 6. 点云 ============================== */

  var vertexShader = [
    'attribute float aVal;',
    'attribute float aSolid;',
    'uniform sampler2D uLut;',
    'uniform float uMin;',
    'uniform float uMax;',
    'uniform float uSize;',
    'uniform vec3 uSolidColor;',
    'varying vec3 vColor;',
    'void main() {',
    '  float d = max(uMax - uMin, 1e-6);',
    '  float t = clamp((aVal - uMin) / d, 0.0, 1.0);',
    '  vColor = mix(texture2D(uLut, vec2(t, 0.5)).rgb, uSolidColor, aSolid);',
    '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
    '  gl_Position = projectionMatrix * mv;',
    '  gl_PointSize = uSize;',
    '}'
  ].join('\n');

  var fragmentShader = [
    'varying vec3 vColor;',
    'void main() {',
    '  vec2 d = gl_PointCoord - vec2(0.5);',
    '  float r2 = dot(d, d);',
    '  if (r2 > 0.25) discard;',
    '  float a = 1.0 - smoothstep(0.16, 0.25, r2);',
    '  gl_FragColor = vec4(vColor, a);',
    '}'
  ].join('\n');

  var lutTex = null;

  function initLut() {
    var lut = buildLut(state.cmap, state.reverse);
    if (!lutTex) {
      lutTex = new THREE.DataTexture(lut, 256, 1, THREE.RGBAFormat);
      lutTex.minFilter = THREE.LinearFilter;
      lutTex.magFilter = THREE.LinearFilter;
      lutTex.wrapS = THREE.ClampToEdgeWrapping;
      lutTex.wrapT = THREE.ClampToEdgeWrapping;
      lutTex.needsUpdate = true;
    } else {
      lutTex.image.data.set(lut);
      lutTex.needsUpdate = true;
    }
    $('bar').style.background = cssGradient(state.cmap, state.reverse);
  }

  // 压力测试：把每帧点云沿数据 y 方向复制 mul 份，凑出 N 百万点；坐标只建一份，各帧共用
  function makeStressFrames(frames, mul) {
    var reps = Math.max(1, Math.round(mul));
    var base = frames[0];
    var n = base.n, N = n * reps;
    var pos = new Float32Array(N * 3);
    for (var r = 0; r < reps; r++) {
      var dy = (r - (reps - 1) / 2) * 0.012;
      for (var i = 0; i < n; i++) {
        var j = r * n + i;
        pos[j * 3] = base.pos[i * 3];
        pos[j * 3 + 1] = base.pos[i * 3 + 1] + dy;
        pos[j * 3 + 2] = base.pos[i * 3 + 2];
      }
    }
    return frames.map(function (f, k) {
      var val = new Float32Array(N);
      for (var r2 = 0; r2 < reps; r2++) val.set(f.val, r2 * n);
      return {
        n: N, nFluid: f.nFluid * reps,
        pos: pos, val: val, posShared: k > 0,
        min: f.min, max: f.max, pLo: f.pLo, pHi: f.pHi
      };
    });
  }

  function makeCloud(f) {
    var geo = new THREE.BufferGeometry();
    // 数据 (x,y,z) -> 场景 (x, z, y)
    var pos = new Float32Array(f.n * 3);
    for (var i = 0; i < f.n; i++) {
      pos[i * 3] = f.pos[i * 3];
      pos[i * 3 + 1] = f.pos[i * 3 + 2];
      pos[i * 3 + 2] = f.pos[i * 3 + 1];
    }
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aVal', new THREE.BufferAttribute(f.val.slice(), 1));
    // particles are written fluid-first (header ntotal), then solids/rotor/walls:
    // flag them once so the shader can paint them grey independently of |v|
    var solid = new Float32Array(f.n);
    var nf = (f.nFluid == null) ? f.n : Math.min(f.nFluid, f.n);
    for (var si = nf; si < f.n; si++) solid[si] = 1.0;
    geo.setAttribute('aSolid', new THREE.BufferAttribute(solid, 1));
    geo.computeBoundingSphere();

    var mat = new THREE.ShaderMaterial({
      uniforms: {
        uLut: { value: lutTex },
        uMin: { value: 0 },
        uMax: { value: 1 },
        uSize: { value: state.size * renderer.getPixelRatio() },
        uSolidColor: { value: new THREE.Color(88 / 255, 94 / 255, 104 / 255) }
      },
      vertexShader: vertexShader,
      fragmentShader: fragmentShader,
      transparent: true,
      depthTest: true,
      depthWrite: true,
      blending: THREE.NormalBlending
    });

    var pts = new THREE.Points(geo, mat);
    pts.frustumCulled = true;
    pts.userData.posRef = f.pos;
    return pts;
  }

  function applyFrame(idx) {
    if (!state.frames.length) return;
    idx = ((idx % state.frames.length) + state.frames.length) % state.frames.length;
    state.frame = idx;
    var f = state.frames[idx];

    if (!cloud || cloud.geometry.getAttribute('position').count !== f.n) {
      if (cloud) { scene.remove(cloud); cloud.geometry.dispose(); cloud.material.dispose(); }
      cloud = makeCloud(f);
      scene.add(cloud);
    } else {
      // 网格固定时各帧坐标是同一个数组，不必重复拷贝（90 万点 × 34 帧的动画流畅度差别明显）
      if (!(f.posShared && cloud.userData.posRef === f.pos)) {
        var pos = cloud.geometry.getAttribute('position');
        var arr = pos.array;
        for (var i = 0; i < f.n; i++) {
          arr[i * 3] = f.pos[i * 3];
          arr[i * 3 + 1] = f.pos[i * 3 + 2];
          arr[i * 3 + 2] = f.pos[i * 3 + 1];
        }
        pos.needsUpdate = true;
        cloud.userData.posRef = f.pos;
      }
      var a = cloud.geometry.getAttribute('aVal');
      a.array.set(f.val);
      a.needsUpdate = true;
    }
    updateRange();
    $('frameSlider').value = String(idx);
    $('frameInfo').textContent = (idx + 1) + ' / ' + state.frames.length;
    $('statFrame').textContent = (idx + 1) + ' / ' + state.frames.length;
    $('vRange').textContent = fmt(f.min) + ' ~ ' + fmt(f.max);
  }

  function updateRange() {
    var f = state.frames[state.frame];
    if (!f || !cloud) return;
    var mn, mx;
    if (state.rangeMode === 'global') {
      mn = state.gLo; mx = state.gHi;          // 全程 1%–99% 分位，去掉极值干扰
    } else if (state.rangeMode === 'frame') {
      mn = f.pLo; mx = f.pHi;                  // 本帧 1%–99% 分位
    } else {
      mn = state.vmin; mx = state.vmax;
    }
    if (mx <= mn) mx = mn + 1;
    cloud.material.uniforms.uMin.value = mn;
    cloud.material.uniforms.uMax.value = mx;
    updateLegendTicks(mn, mx);
  }

  function updateLegendTicks(mn, mx) {
    var box = $('ticks');
    box.innerHTML = '';
    for (var i = 0; i <= 4; i++) {
      var t = i / 4;
      var val = mn + (mx - mn) * t;
      var s = document.createElement('span');
      s.style.bottom = (t * 100) + '%';
      s.textContent = fmt(val);
      box.appendChild(s);
    }
    $('legendTitle').textContent = state.labV;
  }

  /* ============================== 7. 相机控制 ============================== */

  function applyCamera() {
    var c = state.cam;
    var sp = Math.sin(c.phi), cp = Math.cos(c.phi);
    camera.position.set(
      c.target.x + c.radius * sp * Math.sin(c.theta),
      c.target.y + c.radius * cp,
      c.target.z + c.radius * sp * Math.cos(c.theta)
    );
    camera.lookAt(c.target);
  }

  function resize() {
    var w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);

  var drag = null;
  canvas.addEventListener('pointerdown', function (ev) {
    canvas.setPointerCapture(ev.pointerId);
    drag = { lx: ev.clientX, ly: ev.clientY, button: ev.button };
  });
  canvas.addEventListener('pointermove', function (ev) {
    if (!drag) return;
    var dx = ev.clientX - drag.lx, dy = ev.clientY - drag.ly;
    drag.lx = ev.clientX; drag.ly = ev.clientY;
    if (drag.button === 0) {
      state.cam.theta -= dx * 0.006;
      state.cam.phi = clamp(state.cam.phi - dy * 0.006, 0.12, Math.PI - 0.12);
    } else {
      var right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
      var up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
      state.cam.target.addScaledVector(right, -dx * state.cam.radius * 0.0016);
      state.cam.target.addScaledVector(up, dy * state.cam.radius * 0.0016);
    }
    applyCamera();
  });
  canvas.addEventListener('pointerup', function () { drag = null; });
  canvas.addEventListener('pointerleave', function () { drag = null; });
  canvas.addEventListener('contextmenu', function (ev) { ev.preventDefault(); });
  canvas.addEventListener('wheel', function (ev) {
    ev.preventDefault();
    var k = Math.exp((ev.deltaY > 0 ? 1 : -1) * 0.08);
    state.cam.radius = clamp(state.cam.radius * k, 0.3, 60);
    applyCamera();
  }, { passive: false });

  /* ============================== 8. 导航球 ============================== */

  var triadRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  triadRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  triadRenderer.setSize(150, 150, false);
  triadRenderer.setClearAlpha(0);
  $('triad').appendChild(triadRenderer.domElement);
  triadRenderer.domElement.style.width = '150px';
  triadRenderer.domElement.style.height = '150px';

  var triadScene = new THREE.Scene();
  var triadCam = new THREE.PerspectiveCamera(35, 1, 0.1, 20);

  (function buildTriad() {
    var len = 1.0;
    var matAxis = new THREE.LineBasicMaterial({ color: 0x111111 });
    function axis(v, color) {
      var g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0), v.clone().multiplyScalar(len)
      ]);
      triadScene.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: color })));
      var tip = v.clone().multiplyScalar(len);
      var head = new THREE.Mesh(
        new THREE.ConeGeometry(0.055, 0.18, 12),
        new THREE.MeshBasicMaterial({ color: color })
      );
      head.position.copy(tip);
      head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize());
      triadScene.add(head);
    }
    axis(new THREE.Vector3(1, 0, 0), 0x111111);
    axis(new THREE.Vector3(0, 1, 0), 0x111111);
    axis(new THREE.Vector3(0, 0, 1), 0x111111);

    function lab(text, v, h) {
      var s = makeTextSprite(text, { height: h, bold: true });
      s.material.depthTest = false;
      s.position.copy(v);
      triadScene.add(s);
    }
    lab('X', new THREE.Vector3(1.26, 0.05, 0), 0.30);
    lab('Y', new THREE.Vector3(0, 1.26, 0), 0.30);
    lab('Z', new THREE.Vector3(0, 0.05, 1.26), 0.30);

    var cube = new THREE.Mesh(
      new THREE.BoxGeometry(0.30, 0.30, 0.30),
      new THREE.MeshBasicMaterial({ color: 0xd8dde3 })
    );
    cube.position.set(0, 0, 0);
    triadScene.add(cube);
    var ce = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.30, 0.30, 0.30)),
      new THREE.LineBasicMaterial({ color: 0x222222 })
    );
    ce.position.set(0, 0, 0);
    triadScene.add(ce);
  })();

  function renderTriad() {
    var dir = camera.position.clone().sub(state.cam.target).normalize();
    triadCam.position.copy(dir.multiplyScalar(3.4));
    triadCam.up.copy(camera.up);
    triadCam.lookAt(0, 0, 0);
    triadRenderer.render(triadScene, triadCam);
  }

  /* ============================== 9. 载入数据 ============================== */

  function setProgress(p, text, sub) {
    $('loadBar').style.width = (clamp(p, 0, 1) * 100).toFixed(0) + '%';
    if (text != null) $('loadText').textContent = text;
    if (sub != null) $('loadSub').textContent = sub;
  }

  var PREFIXES = ['../仿真数据/', '仿真数据/', 'data/'];

  /* ?fmt=sphbin：直接读求解器写的二进制帧（128 B 头 + num×4 个 float32/float64），
     不再需要先转成 .dat 文本。?keep=N 只保留前 N 个粒子（丢掉壁面点）。 */
  var QSP = new URLSearchParams(location.search);
  var SPHBIN = QSP.get('fmt') === 'sphbin';
  var SPHKEEP = Math.max(0, Math.round(+QSP.get('keep') || 0));
  var FRAMEEXT = SPHBIN ? '.sphbin' : '.dat';

  function tryFetch(prefix, name) {
    return fetch(prefix + name + FRAMEEXT).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return SPHBIN ? r.arrayBuffer() : r.text();
    });
  }

  /* 解析 SPHBIN 结果帧：magic 'SPHBIN', version 1, header 128, num, ..., flags bit2=float32 */
  function parseSphbin(buf, reusePos) {
    var dv = new DataView(buf);
    var magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2),
                                    dv.getUint8(3), dv.getUint8(4), dv.getUint8(5));
    if (magic !== 'SPHBIN') throw new Error('不是 SPHBIN 文件');
    var version = dv.getUint32(8, true), hsize = dv.getUint32(12, true);
    var num = dv.getUint32(16, true), nfields = dv.getUint32(28, true), flags = dv.getUint32(36, true);
    if (version !== 1 || hsize !== 128 || nfields !== 4) {
      throw new Error('SPHBIN 头不支持：version=' + version + ' header=' + hsize + ' nfields=' + nfields);
    }
    var n = SPHKEEP > 0 ? Math.min(SPHKEEP, num) : num;
    var nFluid = Math.min(dv.getUint32(20, true), n);
    var arr = (flags & 4) ? new Float32Array(buf, 128, num * 4)
                          : new Float64Array(buf, 128, num * 4);
    var reuse = reusePos && reusePos.length === n * 3;
    var pos = reuse ? null : new Float32Array(n * 3);
    var val = new Float32Array(n);
    var vmin = Infinity, vmax = -Infinity;
    for (var i = 0; i < n; i++) {
      var o = i * 4;
      if (!reuse) { pos[i * 3] = arr[o]; pos[i * 3 + 1] = arr[o + 1]; pos[i * 3 + 2] = arr[o + 2]; }
      var v = arr[o + 3];
      if (!isFinite(v)) v = 0;
      val[i] = v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    if (n === 0) throw new Error('SPHBIN 里没有粒子');
    var pq = percentiles(val, n);
    return {
      n: n,
      nFluid: nFluid,
      pos: reuse ? reusePos : pos.subarray(0, n * 3),
      posShared: !!reuse,
      val: val,
      min: vmin,
      max: vmax,
      pLo: pq.lo,
      pHi: pq.hi
    };
  }

  function detectPrefix() {
    var q = new URLSearchParams(location.search).get('data');
    if (q) {
      var p0 = q.endsWith('/') ? q : q + '/';
      return tryFetch(p0, 'result1').then(function (raw) { return { prefix: p0, raw: raw }; });
    }
    var i = 0;
    function next() {
      if (i >= PREFIXES.length) return Promise.reject(new Error('找不到数据目录'));
      var p = PREFIXES[i++];
      return tryFetch(p, 'result1').then(function (raw) { return { prefix: p, raw: raw }; })
        .catch(function () { return next(); });
    }
    return next();
  }

  function loadAll() {
    var t0 = performance.now();
    return detectPrefix().then(function (first) {
      var prefix = first.prefix;
      var frames = [];
      var basePos = null;

      function addFrame(raw) {
        var f = SPHBIN ? parseSphbin(raw, state.poslive ? null : basePos)
                       : parseDat(raw, state.poslive ? null : basePos);
        if (!basePos) basePos = f.pos;
        frames.push(f);
        setProgress(Math.min(0.95, 0.06 + frames.length * 0.03),
          '正在解析第 ' + frames.length + ' 帧…',
          '数据目录：' + prefix + '（' + f.n.toLocaleString() + ' 点/帧）');
      }

      // 有的算例从 result0 开始，先探一下
      return fetch(prefix + 'result0' + FRAMEEXT).then(function (r) {
        if (!r.ok) throw new Error('no result0');
        return SPHBIN ? r.arrayBuffer() : r.text();
      }).catch(function () { return null; }).then(function (t0) {
        var has0 = !!t0;
        if (has0) addFrame(t0);
        addFrame(first.raw);

        var n = 2;
        var want = state.mul > 1 ? Math.min(state.maxFrames, Math.max(2, state.dyn || 2)) : state.maxFrames;
        function step() {
          if (frames.length >= want) return Promise.resolve();
          if (n > state.maxFrames + 2) return Promise.resolve();
          return tryFetch(prefix, 'result' + n).then(function (raw) {
            addFrame(raw);
            n++;
            return step();
          }).catch(function () { return; });
        }
        return step().then(function () {
          return { prefix: prefix, frames: frames, firstNo: has0 ? 0 : 1 };
        });
      });
    }).then(function (res) {
      applyLoaded(res.frames, res.prefix, res.firstNo);
      var sec = (performance.now() - t0) / 1000;
      window.__viewer.loadSec = sec;
      console.log('加载耗时', sec.toFixed(2), 's，帧数', res.frames.length);
    });
  }

  function applyLoaded(frames, prefix, firstNo) {
    if (state.mul > 1) frames = makeStressFrames(frames, state.mul);
    state.frames = frames;
    state.frame = 0;
    state.n = frames[0].n;
    state.firstNo = firstNo == null ? 1 : firstNo;

    var b = { x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity, z0: Infinity, z1: -Infinity };
    var gmin = Infinity, gmax = -Infinity, gLo = Infinity, gHi = -Infinity;
    for (var f = 0; f < frames.length; f++) {
      var fr = frames[f];
      if (fr.min < gmin) gmin = fr.min;
      if (fr.max > gmax) gmax = fr.max;
      if (fr.pLo < gLo) gLo = fr.pLo;
      if (fr.pHi > gHi) gHi = fr.pHi;
      if (fr.posShared) continue;              // 坐标与首帧共用，不必重复求包围盒
      for (var i = 0; i < fr.n; i++) {
        var x = fr.pos[i * 3], y = fr.pos[i * 3 + 1], z = fr.pos[i * 3 + 2];
        if (x < b.x0) b.x0 = x; if (x > b.x1) b.x1 = x;
        if (y < b.y0) b.y0 = y; if (y > b.y1) b.y1 = y;
        if (z < b.z0) b.z0 = z; if (z > b.z1) b.z1 = z;
      }
    }
    state.bounds = b;
    // ?box=x0,y0,z0,x1,y1,z1 — pin the frame to the real computational domain
    // instead of the particle extent (particles that leak/exit would otherwise
    // drag the box and the camera framing from frame to frame)
    if (state.box) { b = state.box; state.bounds = b; }
    state.gmin = gmin;
    state.gmax = gmax;
    state.gLo = gLo;
    state.gHi = gHi;

    initLut();
    buildAxes(b);
    scene.add(axesGroup);

    $('nPts').textContent = state.n.toLocaleString();
    $('nFrames').textContent = String(frames.length);

    var opts = $('dataSel').options;
    for (var oi = 0; oi < opts.length; oi++) {
      if (opts[oi].value === prefix) { $('dataSel').value = prefix; break; }
    }
    $('frameSlider').max = String(frames.length - 1);
    var lastNo = state.firstNo + frames.length - 1;
    $('src').textContent = prefix === '本地文件'
      ? '数据：本地文件 result' + state.firstNo + '…' + lastNo + '.dat'
      : '数据：' + prefix + 'result' + state.firstNo + '…' + lastNo + '.dat';

    $('rangeSel').value = state.rangeMode;
    $('manualRow').style.display = state.rangeMode === 'manual' ? 'flex' : 'none';
    if (state.rangeMode === 'manual') {
      if (!state.vminSet) state.vmin = gLo;
      if (!state.vmaxSet) state.vmax = gHi;
      $('vmin').value = Math.round(state.vmin);
      $('vmax').value = Math.round(state.vmax);
    }

    // 点特别密时自动收小点径，免得上百万点糊成一片
    if (!state.sizeSet && state.n > 600000) {
      state.size = 2.4;
      $('sizeRange').value = '2.4';
      $('sizeVal').textContent = '2.4';
    }

    fitCamera();
    applyFrame(state.startFrame || 0);
    setProgress(1, '', '');
    $('loading').classList.remove('hint');
    if ($('pickBtn')) $('pickBtn').style.display = 'none';
    $('loading').classList.add('hide');
    window.__viewer.ready = true;
  }

  function fitCamera() {
    var b = state.bounds;
    var c = new THREE.Vector3((b.x0 + b.x1) / 2, (b.z0 + b.z1) / 2, (b.y0 + b.y1) / 2);
    var size = Math.max(b.x1 - b.x0, b.z1 - b.z0, b.y1 - b.y0);
    var dist = size / (2 * Math.tan(camera.fov * Math.PI / 360)) * 1.62;
    state.cam.target.copy(c);
    state.cam.radius = dist;
    applyCamera();
  }

  /* ============================== 10. UI ============================== */

  function bindUI() {
    $('fold').addEventListener('click', function () {
      $('hud').classList.toggle('mini');
    });
    $('dataSel').addEventListener('change', function (ev) {
      var keep = {
        range: state.rangeMode,
        vmin: state.vminSet ? state.vmin : '',
        vmax: state.vmaxSet ? state.vmax : ''
      };
      var q = '?data=' + encodeURIComponent(ev.target.value) + '&range=' + keep.range;
      if (keep.vmin !== '') q += '&vmin=' + keep.vmin;
      if (keep.vmax !== '') q += '&vmax=' + keep.vmax;
      location.search = q;
    });
    $('play').addEventListener('click', function () {
      state.playing = !state.playing;
      $('play').textContent = state.playing ? '❚❚' : '▶';
    });
    $('prev').addEventListener('click', function () { applyFrame(state.frame - 1); });
    $('next').addEventListener('click', function () { applyFrame(state.frame + 1); });
    $('frameSlider').addEventListener('input', function (ev) { applyFrame(+ev.target.value); });
    $('fpsSel').addEventListener('change', function (ev) { state.fps = +ev.target.value; });

    $('cmapSel').addEventListener('change', function (ev) {
      state.cmap = ev.target.value;
      initLut();
      updateRange();
    });
    $('reverseChk').addEventListener('change', function (ev) {
      state.reverse = ev.target.checked;
      initLut();
      updateRange();
    });
    $('rangeSel').addEventListener('change', function (ev) {
      state.rangeMode = ev.target.value;
      $('manualRow').style.display = state.rangeMode === 'manual' ? 'flex' : 'none';
      if (state.rangeMode === 'manual') {
        $('vmin').value = Math.round(state.gmin);
        $('vmax').value = Math.round(state.gmax);
        state.vmin = state.gLo; state.vmax = state.gHi;
      }
      updateRange();
    });
    $('vmin').addEventListener('change', function (ev) {
      state.vmin = +ev.target.value; updateRange();
    });
    $('vmax').addEventListener('change', function (ev) {
      state.vmax = +ev.target.value; updateRange();
    });
    $('rotateChk').addEventListener('change', function (ev) { state.autoRotate = ev.target.checked; });
    $('sizeRange').addEventListener('input', function (ev) {
      state.size = +ev.target.value;
      state.sizeSet = true;
      $('sizeVal').textContent = state.size.toFixed(1);
      if (cloud) cloud.material.uniforms.uSize.value = state.size * renderer.getPixelRatio();
    });
    $('resetView').addEventListener('click', function () {
      state.cam.theta = 3.62; state.cam.phi = 1.26;
      fitCamera();
    });

    /* 打开本地文件 / 文件夹 */
    var fileInput = $('file');
    var dirInput = $('dir');
    $('openBtn').addEventListener('click', function () { fileInput.click(); });
    if (dirInput) $('dirBtn').addEventListener('click', function () { dirInput.click(); });
    if ($('pickBtn')) $('pickBtn').addEventListener('click', function () { if (dirInput) dirInput.click(); else fileInput.click(); });
    fileInput.addEventListener('change', function () {
      if (fileInput.files && fileInput.files.length) loadFiles(fileInput.files);
      fileInput.value = '';
    });
    if (dirInput) {
      dirInput.addEventListener('change', function () {
        if (dirInput.files && dirInput.files.length) loadFiles(dirInput.files);
        dirInput.value = '';
      });
    }
    window.addEventListener('dragover', function (ev) { ev.preventDefault(); });
    window.addEventListener('drop', function (ev) {
      ev.preventDefault();
      if (!ev.dataTransfer) return;
      if (filesFromDataTransfer(ev.dataTransfer)) return;   // 拖的是文件夹
      if (ev.dataTransfer.files && ev.dataTransfer.files.length) loadFiles(ev.dataTransfer.files);
    });

    /* 键盘 */
    window.addEventListener('keydown', function (ev) {
      if (ev.target && /INPUT|SELECT|TEXTAREA/.test(ev.target.tagName)) return;
      if (ev.code === 'Space') {
        ev.preventDefault();
        $('play').click();
      } else if (ev.key === 'ArrowLeft') {
        applyFrame(state.frame - 1);
      } else if (ev.key === 'ArrowRight') {
        applyFrame(state.frame + 1);
      } else if (ev.key === 'r' || ev.key === 'R') {
        $('resetView').click();
      }
    });

    /* 录制 */
    var recorder = null, chunks = [];
    $('recBtn').addEventListener('click', function () {
      if (recorder && recorder.state === 'recording') {
        recorder.stop();
        return;
      }
      var stream = canvas.captureStream(30);
      var mime = 'video/webm;codecs=vp9';
      if (!MediaRecorder.isTypeSupported(mime)) mime = 'video/webm;codecs=vp8';
      if (!MediaRecorder.isTypeSupported(mime)) mime = 'video/webm';
      chunks = [];
      recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 12000000 });
      recorder.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
      recorder.onstop = function () {
        var blob = new Blob(chunks, { type: mime });
        var a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = '粒子动画_' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-') + '.webm';
        a.click();
        setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
        $('recBtn').textContent = '录制视频（WebM）';
        $('recBtn').classList.add('primary');
        toast('已保存 WebM 视频');
      };
      recorder.start();
      $('recBtn').textContent = '停止录制';
      $('recBtn').classList.remove('primary');
      toast('开始录制，再次点击结束');
    });
  }

  function loadFiles(fileList) {
    var files = Array.prototype.slice.call(fileList).filter(function (f) {
      return /\.(dat|txt|csv)$/i.test(f.name);
    });
    if (!files.length) { toast('没有找到 .dat 文件'); return; }
    files.sort(function (a, b) {
      var na = parseInt((a.name.match(/\d+/) || [0])[0], 10);
      var nb = parseInt((b.name.match(/\d+/) || [0])[0], 10);
      return na - nb || a.name.localeCompare(b.name);
    });
    // 压力测试模式下同样支持本地文件：只取首帧复制
    var want = state.mul > 1 ? Math.min(files.length, Math.max(2, state.dyn || 2)) : files.length;
    files = files.slice(0, want);

    $('loading').classList.remove('hide');
    var frames = [];
    var basePos = null, firstNo = null, i = 0;
    function next() {
      if (i >= files.length) {
        if (!frames.length) { setProgress(0, '没有可读取的文件', ''); return; }
        applyLoaded(frames, '本地文件', firstNo == null ? 0 : firstNo);
        return;
      }
      var f = files[i++];
      setProgress(i / files.length, '正在解析 ' + f.name, i + ' / ' + files.length);
      f.text().then(function (txt) {
        var fr = parseDat(txt, basePos);
        if (!basePos) basePos = fr.pos;
        if (firstNo == null) {
          var m = f.name.match(/result\s*(\d+)/i);
          firstNo = m ? +m[1] : 1;
        }
        frames.push(fr);
        next();
      }).catch(function (err) {
        console.error(err);
        toast('解析失败：' + f.name);
        next();
      });
    }
    next();
  }

  // 拖进来的可能是文件夹：递归取里层的 .dat 文件
  function filesFromDataTransfer(dt) {
    var out = [];
    function walk(entry, done) {
      if (!entry) { done(); return; }
      if (entry.isFile) {
        entry.file(function (f) {
          if (/\.(dat|txt|csv)$/i.test(f.name)) out.push(f);
          done();
        }, function () { done(); });
      } else if (entry.isDirectory) {
        var reader = entry.createReader();
        var all = [];
        (function readMore() {
          reader.readEntries(function (batch) {
            if (!batch.length) {
              var k = 0;
              (function stepDir() {
                if (k >= all.length) { done(); return; }
                walk(all[k++], stepDir);
              })();
              return;
            }
            all = all.concat(Array.prototype.slice.call(batch));
            readMore();
          }, function () { done(); });
        })();
      } else {
        done();
      }
    }
    var items = dt.items;
    if (!items || !items.length || !items[0].webkitGetAsEntry) return null;
    var entries = [];
    for (var i = 0; i < items.length; i++) {
      var e = items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
      if (e) entries.push(e);
    }
    if (!entries.length) return null;
    var pending = entries.length;
    entries.forEach(function (e) {
      walk(e, function () { if (--pending === 0) loadFiles(out); });
    });
    return out;
  }

  /* ============================== 11. 主循环 ============================== */

  var last = performance.now();
  var acc = 0;
  var fpsAcc = 0, fpsN = 0, animAcc = 0, animN = 0;

  function loop(now) {
    requestAnimationFrame(loop);
    var dt = Math.min((now - last) / 1000, 0.1);
    last = now;

    if (state.playing && state.frames.length > 1) {
      acc += dt;
      var step = 1 / Math.max(state.fps, 0.1);
      while (acc >= step) {
        acc -= step;
        applyFrame((state.frame + 1) % state.frames.length);
        animN++;
      }
    }
    if (state.autoRotate) {
      state.cam.theta += dt * 0.045;
      applyCamera();
    }
    renderer.render(scene, camera);
    renderTriad();

    fpsAcc += dt; fpsN++;
    if (fpsAcc > 0.25) {
      var f = fpsN / fpsAcc;
      $('fps').textContent = f.toFixed(0);
      $('fpsBig').textContent = f.toFixed(0);
      fpsAcc = 0; fpsN = 0;
    }
    animAcc += dt;
    if (animAcc > 1) {
      $('statRate').textContent = (animN / animAcc).toFixed(1);
      animAcc = 0; animN = 0;
    }
    $('statFrame').textContent = state.frames.length
      ? (state.frame + 1) + ' / ' + state.frames.length
      : '—';
  }

  /* ============================== 12. 启动 ============================== */

  window.__viewer = {
    ready: false,
    get frames() { return state.frames.length; },
    get n() { return state.n; },
    setFrame: function (i) { applyFrame(i); state.playing = false; $('play').textContent = '▶'; },
    setCamera: function (theta, phi, radius) {
      if (theta != null) state.cam.theta = theta;
      if (phi != null) state.cam.phi = phi;
      if (radius != null) state.cam.radius = radius;
      applyCamera();
    },
    // data coordinates (x, y, z) -> three.js (x, z, y); lets a capture focus on
    // one region (e.g. the first wall) without narrowing ?box= and its wireframe
    setTarget: function (x, y, z) {
      state.cam.target.set(x, z, y);
      applyCamera();
    },
    // stats() 返回的 target 已经是 three.js 坐标，必须原样写回；走 setTarget
    // 会把 y/z 再交换一次，导致第二批起机位跳变（每 60 帧一个接缝）。
    setTargetRaw: function (x, y, z) {
      state.cam.target.set(x, y, z);
      applyCamera();
    },
    setSize: function (s) {
      state.size = s;
      if (cloud) cloud.material.uniforms.uSize.value = s * renderer.getPixelRatio();
    },
    setCmap: function (name, reverse) {
      state.cmap = name; state.reverse = !!reverse;
      initLut(); updateRange();
    },
    setRotate: function (on) { state.autoRotate = !!on; },
    loadFiles: function (fs) { loadFiles(fs); },
    // 供无头截图脚本读取：本批数据的百分位色标范围 + fitCamera 之后的机位
    stats: function () {
      var c = state.cam;
      return {
        n: state.n, frames: state.frames.length,
        gLo: state.gLo, gHi: state.gHi,
        gmin: state.gmin, gmax: state.gmax,
        bounds: state.bounds,
        cam: { theta: c.theta, phi: c.phi, radius: c.radius,
               tx: c.target.x, ty: c.target.y, tz: c.target.z }
      };
    },
    // 把色标钉死在 [lo, hi]，后续批次用同一范围，避免批与批之间色标跳变
    setRange: function (lo, hi) {
      state.rangeMode = 'manual';
      state.vmin = +lo; state.vmax = +hi;
      state.vminSet = true; state.vmaxSet = true;
      updateRange();
    }
  };

  /* URL 参数（便于分享视角 / 自动截图） */
  (function applyQuery() {
    var q = new URLSearchParams(location.search);
    if (q.get('theta')) state.cam.theta = +q.get('theta');
    if (q.get('phi')) state.cam.phi = +q.get('phi');
    if (q.get('radius')) state.cam.radius = +q.get('radius');
    if (q.get('size')) { state.size = +q.get('size'); state.sizeSet = true; }
    $('sizeRange').value = String(state.size);
    $('sizeVal').textContent = state.size.toFixed(1);
    if (q.get('cmap')) state.cmap = q.get('cmap');
    if (q.get('reverse')) state.reverse = q.get('reverse') === '1';
    if (q.get('fps')) state.fps = +q.get('fps');
    if (q.get('play') === '0') state.playing = false;
    if (q.get('rot') === '0') state.autoRotate = false;
    if (q.get('frame')) state.startFrame = +q.get('frame');
    if (q.get('range')) state.rangeMode = q.get('range');
    if (q.get('vmin') != null) { state.vmin = +q.get('vmin'); state.vminSet = true; }
    if (q.get('vmax') != null) { state.vmax = +q.get('vmax'); state.vmaxSet = true; }
    if (state.vminSet || state.vmaxSet) state.rangeMode = state.rangeMode || 'manual';
    if (q.get('mul')) state.mul = Math.max(1, Math.round(+q.get('mul') || 1));
    if (q.get('poslive') === '1') state.poslive = true;
    if (q.get('box')) {
      var bx = q.get('box').split(',').map(Number);
      if (bx.length === 6 && bx.every(function (v) { return isFinite(v); })) {
        state.box = { x0: bx[0], y0: bx[1], z0: bx[2], x1: bx[3], y1: bx[4], z1: bx[5] };
      }
    }
    if (q.get('dyn')) state.dyn = Math.max(2, Math.round(+q.get('dyn') || 2));
    if (q.get('maxframes')) state.maxFrames = Math.max(2, Math.round(+q.get('maxframes') || 400));
    if (q.get('ax')) {
      var ax = q.get('ax').split(',');
      if (ax[0]) state.labX = ax[0];
      if (ax[1]) state.labY = ax[1];
      if (ax[2]) state.labZ = ax[2];
    }
    if (q.get('val')) state.labV = q.get('val');
  })();

  resize();
  bindUI();
  initLut();
  applyCamera();
  requestAnimationFrame(loop);

  // 单文件（file://）模式下没有可用的数据接口，只能靠「打开文件夹」或拖拽
  var IS_FILE = location.protocol === 'file:';
  if (IS_FILE) {
    var dsSel = $('dataSel');
    var dsRow = dsSel && dsSel.parentNode;
    if (dsRow) dsRow.style.display = 'none';
  }

  setProgress(0.02, '正在读取数据…', '');
  if (IS_FILE) {
    setProgress(0, '把「仿真数据」文件夹拖到窗口里', '或点左上角「打开文件夹…」选择该目录（也可以「打开 .dat…」多选文件）');
  }
  loadAll().catch(function (err) {
    console.error(err);
    $('loadText').textContent = IS_FILE ? '把「仿真数据」文件夹拖到窗口里' : '没有自动找到数据';
    $('loadSub').innerHTML = IS_FILE
      ? '或点下面的按钮选择「仿真数据」/「仿真数据2」目录，也可以「打开 .dat…」多选文件。'
      : '把「仿真数据」或「仿真数据2」文件夹拖到窗口里，或点左上角「打开文件夹…」选择目录；也可以「打开 .dat…」多选文件。';
    $('loading').classList.add('hint');
    if (IS_FILE && $('pickBtn')) $('pickBtn').style.display = '';
    window.__viewer.error = String(err && err.message || err);
  });
})();
