/* ==========================================================================
   CORTEX v4.3 — Interactive WebGL + Canvas2D + Institutional Lab Engine
   100% Data-Driven from window.CORTEX_DATA (assets/data.js)
   ========================================================================== */

(function () {
  const DATA = window.CORTEX_DATA;
  if (!DATA) return;

  const PAL = {
    ink: '#ECEEF2',
    ink2: '#A6AFBE',
    ink3: '#6C778A',
    grid: 'rgba(236, 238, 242, 0.08)',
    teal: '#6DA8B5',
    tealFill: 'rgba(109, 168, 181, 0.20)',
    gold: '#C8A97E',
    goldFill: 'rgba(200, 169, 126, 0.22)',
    rust: '#C47474',
    rustFill: 'rgba(196, 116, 116, 0.22)',
    slate: '#8B96A8',
    silver: '#CBD5E1',
  };

  if (!CanvasRenderingContext2D.prototype.roundRect) {
    CanvasRenderingContext2D.prototype.roundRect = function (x, y, w, h, r) {
      const rad = typeof r === 'number' ? r : (Array.isArray(r) ? r[0] : 4);
      this.moveTo(x + rad, y);
      this.arcTo(x + w, y, x + w, y + h, rad);
      this.arcTo(x + w, y + h, x, y + h, rad);
      this.arcTo(x, y + h, x, y, rad);
      this.arcTo(x, y, x + w, y, rad);
      this.closePath();
      return this;
    };
  }

  function prepCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fmtSignedM(v) {
    const sign = v >= 0 ? '+' : '-';
    return `${sign}$${Math.abs(v).toFixed(2)}M`;
  }

  // =========================================================================
  // 1. PERSISTENT THREE.JS WEBGL HORIZON BACKDROP
  // =========================================================================
  const bgState = { scrollProg: 0 };
  function initWebGLBackdrop() {
    if (typeof THREE === 'undefined') return;
    const canvas = document.getElementById('webgl-bg');
    if (!canvas) return;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: 'low-power' });
    } catch (e) { return; }
    renderer.setPixelRatio(1);
    renderer.setSize(window.innerWidth, window.innerHeight);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0A0D12, 0.042);
    const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 6.2, 16.5);

    const geo = new THREE.PlaneGeometry(42, 26, 34, 18);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    const baseXZ = [];
    for (let i = 0; i < pos.count; i++) baseXZ.push([pos.getX(i), pos.getZ(i)]);
    const terrain = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color: 0x6DA8B5, wireframe: true, transparent: true, opacity: 0.14
    }));
    terrain.position.y = -3.4;
    scene.add(terrain);

    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(80 * 3);
    for (let i = 0; i < 80; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 34;
      pPos[i * 3 + 1] = (Math.random() - 0.3) * 10;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 24;
    }
    pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const dust = new THREE.Points(pGeo, new THREE.PointsMaterial({ color: 0xC8A97E, size: 0.095, transparent: true, opacity: 0.42 }));
    scene.add(dust);

    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    let t = 0, last = 0;
    function animate(now) {
      requestAnimationFrame(animate);
      if (document.hidden || now - last < 45) return;
      last = now;
      t += 0.012;
      const sp = bgState.scrollProg;
      const amp = Math.max(0.28, 1.3 - sp * 0.88);
      for (let i = 0; i < pos.count; i++) {
        const [x, z] = baseXZ[i];
        pos.setY(i, Math.sin(x * 0.24 + t) * Math.cos(z * 0.28 - t * 0.7) * 1.1 * amp + Math.sin(x * 0.52 - z * 0.32 + t * 1.2) * 0.32 * amp);
      }
      pos.needsUpdate = true;
      camera.position.x = Math.sin(sp * Math.PI * 1.3) * 3.8;
      camera.position.y = 6.2 - sp * 1.6;
      camera.position.z = 16.5 - Math.sin(sp * Math.PI) * 2.4;
      camera.lookAt(0, -0.8, 0);
      dust.rotation.y = t * 0.12 + sp * 0.45;
      renderer.render(scene, camera);
    }
    requestAnimationFrame(animate);
  }

  // =========================================================================
  // 2. INTERACTIVE 3D WEBGL FORWARD CURVE SURFACE (v4.3 baseline_dfb)
  // =========================================================================
  function init3DSurface() {
    if (typeof THREE === 'undefined') return;
    const wrap = document.getElementById('surface-3d-wrap');
    const canvas = document.getElementById('surface-3d-canvas');
    if (!wrap || !canvas) return;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch (e) { return; }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, wrap.clientWidth / wrap.clientHeight, 0.1, 100);
    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const d1 = new THREE.DirectionalLight(0xC8A97E, 0.95); d1.position.set(10, 14, 10); scene.add(d1);
    const d2 = new THREE.DirectionalLight(0x6DA8B5, 0.65); d2.position.set(-10, 8, -8); scene.add(d2);

    const surf = DATA.surface_3d;
    const nT = surf.d.length, nM = surf.tenors.length;
    const W = 13.0, D = 5.4;
    const geo = new THREE.BufferGeometry();
    const verts = [], cols = [], idxs = [];
    const colLow = new THREE.Color('#23323D');
    const colMid = new THREE.Color('#6DA8B5');
    const colHigh = new THREE.Color('#C8A97E');

    for (let ti = 0; ti < nT; ti++) {
      const x = (ti / (nT - 1) - 0.5) * W;
      for (let mi = 0; mi < nM; mi++) {
        const z = (mi / (nM - 1) - 0.5) * D;
        const price = surf.grid[ti][mi];
        const y = (price - 1.5) * 0.85 - 1.35;
        verts.push(x, y, z);
        const norm = Math.max(0, Math.min(1, (price - 1.75) / 4.2));
        const c = new THREE.Color();
        if (norm < 0.5) c.lerpColors(colLow, colMid, norm * 2);
        else c.lerpColors(colMid, colHigh, (norm - 0.5) * 2);
        cols.push(c.r, c.g, c.b);
      }
    }
    for (let ti = 0; ti < nT - 1; ti++) {
      for (let mi = 0; mi < nM - 1; mi++) {
        const a = ti * nM + mi, b = (ti + 1) * nM + mi, c = (ti + 1) * nM + mi + 1, d = ti * nM + mi + 1;
        idxs.push(a, b, d, b, c, d);
      }
    }
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    geo.setIndex(idxs);
    geo.computeVertexNormals();

    const group = new THREE.Group();
    group.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.44, metalness: 0.24, side: THREE.DoubleSide, transparent: true, opacity: 0.88
    })));
    group.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color: 0xECEEF2, wireframe: true, transparent: true, opacity: 0.14
    })));
    const grid = new THREE.GridHelper(14, 14, 0x334155, 0x1E2633);
    grid.position.y = -1.75;
    group.add(grid);

    const m1Pts = [];
    for (let ti = 0; ti < nT; ti++) {
      m1Pts.push(new THREE.Vector3((ti / (nT - 1) - 0.5) * W, (surf.grid[ti][0] - 1.5) * 0.85 - 1.32, -0.5 * D));
    }
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(m1Pts), new THREE.LineBasicMaterial({ color: 0xC8A97E })));
    scene.add(group);

    let theta = 0.56, phi = 0.96, radius = 15.2;
    let tTheta = theta, tPhi = phi, tRad = radius;
    let dragging = false, px = 0, py = 0, autoSpin = true;

    wrap.addEventListener('pointerdown', (e) => { dragging = true; autoSpin = false; px = e.clientX; py = e.clientY; });
    window.addEventListener('pointerup', () => { dragging = false; });
    window.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      tTheta -= (e.clientX - px) * 0.008;
      tPhi = Math.max(0.28, Math.min(1.42, tPhi - (e.clientY - py) * 0.006));
      px = e.clientX; py = e.clientY;
    });

    const presets = {
      iso: [0.56, 0.96, 15.2],
      top: [0.02, 0.32, 16.0],
      crunch: [-0.88, 1.05, 13.4],
    };
    document.querySelectorAll('#surf-presets button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#surf-presets button').forEach(b => b.classList.remove('active-teal'));
        btn.classList.add('active-teal');
        autoSpin = false;
        const p = presets[btn.dataset.view] || presets.iso;
        [tTheta, tPhi, tRad] = p;
      });
    });

    function resize() {
      const w = wrap.clientWidth, h = wrap.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
    resize();
    window.addEventListener('resize', resize);

    let last = 0;
    function loop(now) {
      requestAnimationFrame(loop);
      if (document.hidden || now - last < 33) return;
      last = now;
      if (autoSpin) tTheta += 0.0035;
      theta += (tTheta - theta) * 0.08;
      phi += (tPhi - phi) * 0.08;
      radius += (tRad - radius) * 0.08;
      camera.position.set(
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi) + 0.5,
        radius * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(0, 0.25, 0);
      renderer.render(scene, camera);
    }
    requestAnimationFrame(loop);
  }

  // =========================================================================
  // 3. ACT 2: HOTSPOT DIORAMA + 3-TIER PROMPT SANDWICH
  // =========================================================================
  const DIORAMA_INFO = {
    nc: { title: '4 家算力云厂（Neocloud 卖方套保）', badge: 'DeepSeek-R1 · 3,801 次全组决策', desc: '差异化杠杆：高杠杆激进扩张型（NC_LEV_HIGH）、稳健中型（NC_MID_CONS）、35% 份额低杠杆云巨头（NC_GIANT_LOW）与中小专精云厂（NC_SPEC_SMALL）。自主决定套保率、期限权重、资本开支乘数与公开表态。' },
    lab: { title: '4 家 AI 实验室（算力买方套保）', badge: 'DeepSeek-R1 · 3,751 次全组决策', desc: '覆盖前沿大模型（LAB_FRONTIER）、推理服务（LAB_INFERENCE）、开源社区（LAB_OPEN）与视频多模态（LAB_VIDEO）。面临下游 API 价格传导（r=0.9104）与周期缺卡生存压力。' },
    mm: { title: '3 家竞争性做市商 + 3 家跨期/基差套利', badge: '快层连续限价簿核心流动性引擎', desc: '低费率返佣（Maker -0.5 / Taker +2.0 bps）下持续双边报价并打通原生 Spread 组合簿。在 DFB 基准中 3 家做市商净盈 +$5.66M，最大回撤不超 2.72%。' },
    fund: { title: '2 家宏观对冲基金 + 2 家趋势 CTA', badge: '均耗 21,733 思维链 tokens', desc: '跨越 1,044 天捕捉产能周期、利率变动与算法效率冲击；在 12 组实验中思考深度居全市场首位（97.1% 算力用于内部推演）。' },
    pred: { title: '1 家机会主义逼空猎手（PREDATOR_APEX）', badge: '44.0% 冰山隐身 · COT 敏锐猎手', desc: '盯防近月空头拥挤度与纯现金追保弱点。在完全黑箱组净亏 -$2.21M（夏普 -1.18）；在统一 15% 近月单向限仓下，即便实时 COT 组其高频逼空盈利也被压制在 +$0.42M。' },
    risk: { title: '2 名危机风控官（RISK_MM / RISK_ARB）', badge: '梯度降温 · 主力 M1 零停牌', desc: '仅在极端波动与蝶式畸变时唤醒，通过放宽报价价差、压低库存上限与精准单停失真远月合约，保住全周期主力 M1 零停牌。' },
    kol: { title: '3 位异质 LLM 舆论 KOL', badge: '101 次全市场情绪广播', desc: 'AI 超级周期多头、泡沫质疑空头与开发者技术派，将多跳新闻与谣言转化为不同传播度的社交情绪波。' },
    retail: { title: '60 名行为金融散户（六大原型）', badge: '小世界社交传染网络', desc: '包含 AI 信仰死多派、追涨杀跌派、泡沫空头派、开发者外推派、社交跟单派与定投佛系派，完整呈现均值回归与单边趋势下的盈亏分化。' },
  };
  function initDiorama() {
    const drawerTitle = document.getElementById('diorama-title');
    const drawerDesc = document.getElementById('diorama-desc');
    const drawerBadge = document.getElementById('diorama-badge');
    document.querySelectorAll('.hotspot').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.hotspot').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const info = DIORAMA_INFO[btn.dataset.role];
        if (!info) return;
        drawerTitle.textContent = info.title;
        drawerDesc.textContent = info.desc;
        drawerBadge.textContent = info.badge;
      });
    });
  }

  const TIER_CONTENT = {
    t1: {
      title: 'TIER 1 · 系统交易与司库操作手册（固定缓存前缀）',
      code: `# CORTEX CX-SIM v4.3 Autonomous Trading & Treasury Manual\n- Strict Blind-Box Firewall (masked_v4): NO real calendar years, NO real GPU/vendor names.\n- Output 16-dim JSON directive: target_ratio, tenor_weights[M1..Q3], execution_style,\n  margin_buffer_ratio, stop_loss_pct, capex_adjustment, demand_adjustment,\n  public_statement, giant_action (M5 arms only), memory_lesson.\n- Schema validation: 23/13,866 (0.17%) auto-repaired on Retry #1, 0 rule fallbacks.`
    },
    t2: {
      title: 'TIER 2 · 跨主体共享日频市场快照（Prompt Cache 命中率 41.0%）',
      code: `[MARKET] session=538 spot=1.944 r5=-24.4% r20=-24.0% rvol20=47.0% sent=-0.36\n[CURVE]  M1=2.15(+0.21) M2=2.50(+0.56) Q1=2.62(+0.68) Q2=2.22(+0.28) Q3=2.66(+0.72)\n[COT]    mode=delayed_3d | prod_net=-6,412 | cons_net=+7,120 | top2_short_near=48.2%\n[NEWS]   hop0 INDUSTRY_INSIDER cred=0.82 sev=1.00 dir=-0.92: open-weight reasoning\n         efficiency leap (-20.4% demand, +42.4% efficiency, -28.8% API pricing)`
    },
    t3: {
      title: 'TIER 3 · 机构私有账本、信贷契约与永久复盘记忆库',
      code: `[AGENT]  id=NC_LEV_HIGH role=NEOCLOUD | collateral=warehouse_im_plus_vm_repo\n[BOOKS]  eff_hedge=0.820 (lender band 65-85%) | im_util=0.214 | op_cash=$14.9M\n[CREDIT] private_revolver=18.50% APR vs warehouse_vm_repo=5.83% APR (spread 12.67%!)\n[MEMORY] 99.89% of all 13,866 decisions write an episodic memory_lesson injected into\n         subsequent wakeups — creating genuine drawdown trauma & adaptive learning.`
    }
  };
  function initPromptSandwich() {
    const titleEl = document.getElementById('tier-preview-title');
    const codeEl = document.getElementById('tier-preview-code');
    document.querySelectorAll('.tier-card').forEach(card => {
      card.addEventListener('click', () => {
        document.querySelectorAll('.tier-card').forEach(c => c.classList.remove('active'));
        card.classList.add('active');
        const info = TIER_CONTENT[card.dataset.tier];
        if (info) { titleEl.textContent = info.title; codeEl.textContent = info.code; }
      });
    });
  }

  // =========================================================================
  // 4. ACT 3: 4-YEAR FIVE-PHASE MACRO CINEMA + CAUSAL TOGGLE + COBWEB + MM LEDGER
  // =========================================================================
  function initMacroCinema() {
    const canvas = document.getElementById('macro-canvas');
    if (!canvas) return;
    const ts = DATA.ts;
    const N = ts.d.length;
    let cursor = N - 1, playing = false, timer = null;

    const hudDate = document.getElementById('hud-date');
    const hudSpot = document.getElementById('hud-spot');
    const hudM1 = document.getElementById('hud-m1');
    const hudUtil = document.getElementById('hud-util');
    const hudDk = document.getElementById('hud-dk');
    const phaseNote = document.getElementById('macro-phase-note');
    const playBtn = document.getElementById('btn-macro-play');

    const phaseRanges = [
      { id: 'P1', endDate: '2024-03-31', label: 'P1 爆发缺卡 (23Q1–24Q1)：反馈组现货均值 $4.65 vs 无反馈 $5.15，极度缺卡日减少 93 天（275 → 182 天）。' },
      { id: 'P2', endDate: '2024-12-31', label: 'P2 产能爬坡 (24Q2–24Q4)：前期远期高价刺激扩产集中并网，在网有效算力领先 +8.13%，现货峰值由 $4.50 压降至 $3.42。' },
      { id: 'P3', endDate: '2025-09-30', label: 'P3 效率冲击 (25Q1–25Q3)：算法效率跃升将利用率压至 65.2%，低远期价触发需求温和回升 +1.97%，日均成交量升至 1,673 手。' },
      { id: 'P4', endDate: '2026-03-31', label: 'P4 电力轧空 (25Q4–26Q1)：电网并网瓶颈引发反弹；无反馈组飙至 $4.58 且出现 17 天缺卡，反馈组峰值控制在 $3.98、高价缺卡归零。' },
      { id: 'P5', endDate: '2026-12-31', label: 'P5 代际替代 (26Q2–26Q4)：2025 年低价期主动削减资本开支显现滞后效果，2026 年在网产能温和回调 -3.02%，价格平稳收敛。' },
    ];

    function dateToIdx(dt) {
      const i = ts.d.findIndex(d => d >= dt);
      return i < 0 ? N - 1 : i;
    }

    function draw() {
      const { ctx, w, h } = prepCanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      const pad = { l: 52, r: 22, t: 24, b: 36 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const minY = 1.4, maxY = 6.5;
      const xOf = i => pad.l + (i / (N - 1)) * cw;
      const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * ch;

      // Phase background bands
      const bandStarts = ['2023-01-02', '2024-04-01', '2025-01-01', '2025-10-01', '2026-04-01'];
      const bandEnds = ['2024-03-31', '2024-12-31', '2025-09-30', '2026-03-31', '2026-12-31'];
      const bandNames = ['P1 爆发缺卡', 'P2 产能爬坡', 'P3 效率冲击', 'P4 电力轧空', 'P5 代际替代'];
      bandStarts.forEach((s, bi) => {
        const x0 = xOf(dateToIdx(s)), x1 = xOf(dateToIdx(bandEnds[bi]));
        if (bi % 2 === 1) {
          ctx.fillStyle = 'rgba(236,238,242,0.028)';
          ctx.fillRect(x0, pad.t, x1 - x0, ch);
        }
        ctx.fillStyle = PAL.ink3;
        ctx.font = '600 10.5px var(--sans)';
        ctx.textAlign = 'center';
        ctx.fillText(bandNames[bi], (x0 + x1) / 2, pad.t + 12);
      });

      // Grid lines & $4.50 scarcity threshold
      ctx.font = '11px var(--mono)';
      ctx.textAlign = 'right';
      [2, 3, 4, 5, 6].forEach(yv => {
        const y = yOf(yv);
        ctx.strokeStyle = PAL.grid; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.fillText(`$${yv}.0`, pad.l - 8, y + 4);
      });
      const ySc = yOf(4.5);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(196,116,116,0.55)';
      ctx.beginPath(); ctx.moveTo(pad.l, ySc); ctx.lineTo(w - pad.r, ySc); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = PAL.rust; ctx.textAlign = 'left'; ctx.font = '10px var(--mono)';
      ctx.fillText('$4.50 极度缺卡线', pad.l + 6, ySc - 5);

      // Year ticks
      ctx.textAlign = 'center'; ctx.fillStyle = PAL.ink3; ctx.font = '11px var(--mono)';
      ['2023-01-02', '2024-01-02', '2025-01-02', '2026-01-02', '2026-12-31'].forEach(dt => {
        const x = xOf(dateToIdx(dt));
        ctx.fillText(dt.slice(0, 7), x, h - 10);
      });

      // Draw No-DFB Spot (dashed terracotta) up to cursor
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = 'rgba(196,116,116,0.72)'; ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i <= cursor; i++) {
        const x = xOf(i), y = yOf(ts.spot_no[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Draw DFB M1 (champagne gold)
      ctx.strokeStyle = PAL.gold; ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i <= cursor; i++) {
        const x = xOf(i), y = yOf(ts.m1_fb[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Draw DFB Spot (steel-teal glowing line)
      ctx.strokeStyle = PAL.teal; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i <= cursor; i++) {
        const x = xOf(i), y = yOf(ts.spot_fb[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Cursor marker
      const cx = xOf(cursor);
      ctx.strokeStyle = 'rgba(236,238,242,0.28)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ch); ctx.stroke();
      ctx.fillStyle = PAL.teal; ctx.beginPath(); ctx.arc(cx, yOf(ts.spot_fb[cursor]), 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = PAL.gold; ctx.beginPath(); ctx.arc(cx, yOf(ts.m1_fb[cursor]), 3.5, 0, Math.PI * 2); ctx.fill();

      // Legend top-right
      const lx = w - pad.r - 320;
      const items = [
        { col: PAL.teal, txt: 'DFB 基准现货' },
        { col: PAL.gold, txt: 'DFB 近月 M1' },
        { col: PAL.rust, txt: 'No-DFB 现货（虚线）' },
      ];
      ctx.font = '11px var(--sans)'; ctx.textAlign = 'left';
      items.forEach((it, idx) => {
        const xx = lx + idx * 108;
        ctx.fillStyle = it.col; ctx.fillRect(xx, pad.t + 22, 10, 3);
        ctx.fillStyle = PAL.ink2; ctx.fillText(it.txt, xx + 14, pad.t + 27);
      });

      // Update HUD
      hudDate.textContent = ts.d[cursor];
      hudSpot.textContent = `$${ts.spot_fb[cursor].toFixed(2)}`;
      hudM1.textContent = `$${ts.m1_fb[cursor].toFixed(2)}`;
      hudUtil.textContent = `${(ts.util_fb[cursor] * 100).toFixed(1)}%`;
      hudDk.textContent = `${ts.dk_pct[cursor] >= 0 ? '+' : ''}${ts.dk_pct[cursor].toFixed(1)}%`;

      const curDt = ts.d[cursor];
      const activeP = phaseRanges.find(p => curDt <= p.endDate) || phaseRanges[4];
      phaseNote.textContent = activeP.label;
      document.querySelectorAll('#macro-phases .phase-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.phase === activeP.id);
      });
    }

    function stopPlay() {
      playing = false;
      if (timer) clearInterval(timer);
      playBtn.textContent = '▶ 重播四年演化';
    }
    playBtn.addEventListener('click', () => {
      if (playing) { stopPlay(); return; }
      playing = true;
      if (cursor >= N - 2) cursor = 0;
      playBtn.textContent = '⏸ 暂停回放';
      timer = setInterval(() => {
        cursor = Math.min(N - 1, cursor + 3);
        draw();
        if (cursor >= N - 1) stopPlay();
      }, 28);
    });
    document.querySelectorAll('#macro-phases .phase-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        stopPlay();
        const pr = phaseRanges.find(p => p.id === btn.dataset.phase);
        if (pr) { cursor = dateToIdx(pr.endDate); draw(); }
      });
    });

    draw();
    window.addEventListener('resize', draw);
  }

  function initCausalAndCobweb() {
    const cCanvas = document.getElementById('causal-canvas');
    const cobCanvas = document.getElementById('cobweb-canvas');
    const mmCanvas = document.getElementById('mm-canvas');
    let mode = 'both';

    function drawCausal() {
      if (!cCanvas) return;
      const { ctx, w, h } = prepCanvas(cCanvas);
      ctx.clearRect(0, 0, w, h);
      const ts = DATA.ts, N = ts.d.length;
      const pad = { l: 50, r: 20, t: 22, b: 32 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const xOf = i => pad.l + (i / (N - 1)) * cw;
      const yOf = v => pad.t + (1 - (v - 1.5) / 4.7) * ch;

      [2, 3, 4, 5, 6].forEach(yv => {
        const y = yOf(yv);
        ctx.strokeStyle = PAL.grid; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.font = '11px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`$${yv}`, pad.l - 8, y + 4);
      });

      // Shaded scarcity reduction gap when both
      if (mode === 'both') {
        ctx.fillStyle = 'rgba(109,168,181,0.14)';
        ctx.beginPath();
        for (let i = 0; i < N; i++) {
          const x = xOf(i), y = yOf(Math.max(ts.spot_fb[i], ts.spot_no[i]));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        for (let i = N - 1; i >= 0; i--) {
          ctx.lineTo(xOf(i), yOf(Math.min(ts.spot_fb[i], ts.spot_no[i])));
        }
        ctx.closePath(); ctx.fill();
      }

      if (mode === 'both' || mode === 'no') {
        ctx.strokeStyle = PAL.rust; ctx.lineWidth = mode === 'no' ? 2.4 : 1.7;
        ctx.beginPath();
        ts.spot_no.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
        ctx.stroke();
      }
      if (mode === 'both' || mode === 'fb') {
        ctx.strokeStyle = PAL.teal; ctx.lineWidth = 2.4;
        ctx.beginPath();
        ts.spot_fb.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
        ctx.stroke();
      }
      ctx.font = '11px var(--mono)'; ctx.textAlign = 'center'; ctx.fillStyle = PAL.ink3;
      ['2023', '2024', '2025', '2026'].forEach((yr, idx) => {
        ctx.fillText(yr, pad.l + (idx + 0.5) / 4 * cw, h - 10);
      });
    }

    function drawCobweb() {
      if (!cobCanvas) return;
      const { ctx, w, h } = prepCanvas(cobCanvas);
      ctx.clearRect(0, 0, w, h);
      const rows = DATA.annual_cobweb;
      const pad = { l: 46, r: 16, t: 24, b: 30 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const minY = -12, maxY = 11;
      const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * ch;

      [-10, -5, 0, 5, 10].forEach(v => {
        const y = yOf(v);
        ctx.strokeStyle = v === 0 ? 'rgba(236,238,242,0.28)' : PAL.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.font = '10.5px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`${v > 0 ? '+' : ''}${v}%`, pad.l - 6, y + 4);
      });

      const gw = cw / rows.length, bw = Math.min(28, gw * 0.28);
      rows.forEach((r, i) => {
        const cx = pad.l + (i + 0.5) * gw;
        const y0 = yOf(0);
        // dk bar (teal)
        const yk = yOf(r.dk_pct);
        ctx.fillStyle = PAL.teal;
        ctx.fillRect(cx - bw - 3, Math.min(y0, yk), bw, Math.abs(yk - y0));
        ctx.fillStyle = PAL.teal; ctx.font = 'bold 10px var(--mono)'; ctx.textAlign = 'center';
        ctx.fillText(`${r.dk_pct > 0 ? '+' : ''}${r.dk_pct}%`, cx - bw / 2 - 3, r.dk_pct >= 0 ? yk - 5 : yk + 12);
        // dd bar (gold)
        const yd = yOf(r.dd_pct);
        ctx.fillStyle = PAL.gold;
        ctx.fillRect(cx + 3, Math.min(y0, yd), bw, Math.abs(yd - y0));
        ctx.fillStyle = PAL.gold;
        ctx.fillText(`${r.dd_pct > 0 ? '+' : ''}${r.dd_pct}%`, cx + bw / 2 + 3, r.dd_pct >= 0 ? yd - 5 : yd + 12);
        ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--mono)';
        ctx.fillText(r.year, cx, h - 10);
      });
      ctx.font = '10.5px var(--sans)'; ctx.textAlign = 'left';
      ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l + 6, 8, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('在网产能 Δk', pad.l + 19, 16);
      ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l + 106, 8, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('总需求 ΔD', pad.l + 119, 16);
    }

    function drawMM() {
      if (!mmCanvas) return;
      const { ctx, w, h } = prepCanvas(mmCanvas);
      ctx.clearRect(0, 0, w, h);
      const arms = [
        ['baseline_dfb', 'DFB基准'],
        ['multigen_split', 'M4拆合约'],
        ['term_dense_monthly', 'M1 24连月'],
        ['manip_cortex_gov', 'M5四支柱'],
        ['cot_opaque', 'M3黑箱'],
        ['warehouse_im_plus_vm_repo', 'M2仓单回购'],
        ['nodfb', 'No-DFB'],
      ];
      const pad = { l: 46, r: 16, t: 24, b: 30 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const minY = -1.0, maxY = 6.2;
      const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * ch;

      [0, 2, 4, 6].forEach(v => {
        const y = yOf(v);
        ctx.strokeStyle = v === 0 ? 'rgba(236,238,242,0.28)' : PAL.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.font = '10.5px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`$${v}M`, pad.l - 6, y + 4);
      });
      const gw = cw / arms.length, bw = Math.min(30, gw * 0.52);
      arms.forEach(([k, lbl], i) => {
        const m = DATA.mm_ledger[k];
        if (!m) return;
        const cx = pad.l + (i + 0.5) * gw;
        const y0 = yOf(0), yv = yOf(m.mm_pnl_m);
        ctx.fillStyle = m.mm_pnl_m >= 0 ? PAL.teal : PAL.rust;
        ctx.fillRect(cx - bw / 2, Math.min(y0, yv), bw, Math.abs(yv - y0));
        ctx.fillStyle = m.mm_pnl_m >= 0 ? PAL.ink : PAL.rust;
        ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
        ctx.fillText(`${m.mm_pnl_m >= 0 ? '+' : ''}${m.mm_pnl_m.toFixed(2)}`, cx, m.mm_pnl_m >= 0 ? yv - 5 : yv + 11);
        ctx.fillStyle = PAL.ink2; ctx.font = '10px var(--sans)';
        ctx.fillText(lbl, cx, h - 10);
      });
      ctx.fillStyle = PAL.gold; ctx.font = '10.5px var(--sans)'; ctx.textAlign = 'right';
      ctx.fillText('Maker -0.5 / Taker +2.0 bps · 全组穿仓损耗 $0', w - pad.r, 15);
    }

    document.querySelectorAll('#causal-seg button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#causal-seg button').forEach(b => b.classList.remove('active-gold'));
        btn.classList.add('active-gold');
        mode = btn.dataset.mode;
        drawCausal();
      });
    });

    drawCausal(); drawCobweb(); drawMM();
    window.addEventListener('resize', () => { drawCausal(); drawCobweb(); drawMM(); });
  }

  // =========================================================================
  // 5. ACT 4: FLAGSHIP M1–M5 INSTITUTIONAL CONTROL LAB + 12-ARM MATRIX
  // =========================================================================
  const M_LABS = {
    M1: {
      chip: 'M1 · 期限挂牌密度（2+8 季月 vs 24 连月）',
      title: '打通全月度动态价差路由后，24 连月仍致远端死水暴涨 4.8 倍、套保精度腰斩',
      art: './assets/art/trilemma_compute.jpg',
      artCap: '远端 12–24 个月过度细切稀释做市深度，应坚持「近 2 连月 + 远 8 季月」主干',
      kpis: [
        ['-28.2%', '1,227 → 881 手/日', '全市场日均成交量', 'rust'],
        ['-40.3%', '32.5万 → 19.4万手', '原生跨期价差簿成交', 'rust'],
        ['45.5%', '基准仅 9.4% (4.8×)', '12–24 月远端零成交率', 'rust'],
        ['58.5%', '基准 Q2 R² 85.9%', '24 连月远端 IFRS 9 失真', 'gold'],
      ],
      verdict: '在 5 种子离线交叉检验中，24 连月一致复现成交量下滑 31.4%、曲线价差走阔 +57.1%、远端死水率 59.2%、到期偏差放大 +88.3% 与强平增加 2.7 倍。规则结论：算力期货培育期应先将远期流动性集中在季月合约。',
      warn: false,
    },
    M2: {
      chip: 'M2 · 实业仓单抵押四点非单调阶梯',
      title: '剥离假保护后呈真实倒 U 型：IM+VM 回购唯一零破产，92% 宽松抵押重回破产',
      art: './assets/art/m2_collateral_vault.jpg',
      artCap: 'Nano Banana · 物理 GPU 算力机柜通过标准仓单回购桥接清算所（5.83% vs 18.5% 私募贷）',
      kpis: [
        ['0 / 8 破产', '5 种子离线 80%→0%', 'IM+VM 仓单回购唯一全员存活', 'teal'],
        ['-14.3%', '$0.0644 → $0.0552', '盘口平均买卖价差收窄', 'teal'],
        ['+$2.90M', '0 次强平 · 0 次重组', 'NC_LEV_HIGH 借事前托底改善', 'teal'],
        ['31 天追保', 'loose 组重回破产 -$10.45M', '92% IM / 85% MM 触发反噬', 'rust'],
      ],
      verdict: '剥离场外假破产保护后的四点实验（none → 75% IM/50% MM → IM+5.83% VM 回购 → 92% IM/85% MM 无缓冲）呈现纯粹真实的倒 U 型：IM+VM 回购凭事前信心托底令云厂敢于维持高套保比并实现 0 破产；过度放宽至 loose 则在 LLM 端重回破产（31 天追保）且 5 种子离线追保天数暴涨 15 倍。',
      warn: false,
    },
    M3: {
      chip: 'M3 · COT 持仓披露透明度三点消融',
      title: '黑箱彻底冻死猎手（-$2.21M），而统一 15% 近月限仓显著压制了实时披露下的狙击空间',
      art: './assets/art/insolvency_storm.jpg',
      artCap: '对外 T+3 滞后匿名 COT 叠加到期前 15% 近月单向限仓，在透明度与防狙击之间取得稳健平衡',
      kpis: [
        ['-$2.21M', '夏普 -1.18 · 0 次 COT 触发', '完全黑箱组猎手深度亏损', 'teal'],
        ['+$0.42M', '夏普 +0.34 · 1,248 次拦截', '15% 限仓压制实时 COT 逼空', 'gold'],
        ['-$4.28M', '较基准 -$18.73M 显著收窄', '黑箱组云厂减亏明显', 'teal'],
        ['T+3 + 15%', '对内 T+0 · 对外延迟 + 硬限仓', '披露滞后与近月限仓互补联防', 'teal'],
      ],
      verdict: '在全组统一启用 15% 近月单向限仓并封堵价差簿绕过后，完全黑箱令猎手 COT 触发归零并净亏 -$2.21M；而实时 COT 下猎手虽发起 59 次逼空，其盈利被 15% 硬限仓显著压制。对外延迟匿名披露叠加近月限仓是稳健治理组合。',
      warn: false,
    },
    M4: {
      chip: 'M4 · 跨代硬件合约体系三角检验',
      title: '拆代割裂流动性，静态 50/50+1.50× 合并把误差放大 8.2 倍砸垮两家云厂，唯有动态 CF 篮子通关',
      art: './assets/art/cortex_monolith.jpg',
      artCap: 'CX-HGX8 锁定满配训练节点，CX-CUI 用季度动态性能转换系数 CF_g 统一承接多代推理显卡',
      kpis: [
        ['+38.2% 差', '量 -17.4% · 19 次强平', 'M4 拆代合约陷入流动性割裂', 'gold'],
        ['8.2× 误差', '$0.062 → $0.512/hr', '固定 50/50+1.50× 基差失真', 'rust'],
        ['2 / 4 破产', '含稳健云厂 NC_MID_CONS', '静态合并导致云厂总亏 -$39.22M', 'rust'],
        ['$0.062/hr', '1,227 手/日统一深池', '动态 CF_g 篮子兼顾深度与精度', 'teal'],
      ],
      verdict: '采用固定 50/50 权重叠加陈旧固定 1.50× 折算比拼接两代显卡是最危险的制度陷阱：失真价格信号连稳健型云厂也一并拖垮，且 63 日真实物理现货 IFRS 9 解释度跌破 80% 红线（75.8%）。',
      warn: false,
    },
    M5: {
      chip: 'M5 · 云巨头垄断操纵压力测试与四支柱治理',
      title: '弱治理下大模型自主联用拉抬与物理扣卡（9/78）；CORTEX 四支柱实现 100% 自主威慑（0/78）',
      art: './assets/art/m5_oracle_shield.jpg',
      artCap: 'Nano Banana · 35% 份额云巨头的操纵冲动经四支柱治理与单向限仓约束后平复为 0.00 bps',
      kpis: [
        ['9 / 78 次', '17 天失真 · 最大 +832.5 bps', '弱治理下自主联用拉抬+扣卡', 'rust'],
        ['0 / 78 次', '畸变 0.00 bps · 688 次限仓', 'CORTEX 四支柱 100% 自主威慑', 'teal'],
        ['-99.85%', '68.1 → 0.1 bps（5 种子）', '强制对抗离线测试压降基差 63.8%', 'teal'],
        ['+$7.03M', '到期基差 $0.091 → $0.038', 'AI 实验室相对弱治理显著回升', 'gold'],
      ],
      verdict: '诚实边界披露：弱治理中已直接观测到大模型联用「正向报价偏斜 + 物理扣卡（capacity_withholding）」；20% 权重封顶 + 5% 中位数偏离过滤（规则书建议生产级 3×MAD）+ $120k/日罚金击碎了报价操纵，但纯统计预言机无法独自识破隐蔽物理扣卡，必须叠加到期前 15% 单向限仓与链下功耗/利用率独立审计。',
      warn: true,
    },
  };

  function initInstitutionalLab() {
    const canvas = document.getElementById('lab-main-canvas');
    if (!canvas) return;
    let activeM = 'M5'; // Start on M5 or M1 — let's start on M2 or M1! Let's default M1 so reading order is M1→M5.
    activeM = 'M1';

    const mMap = {};
    DATA.master_12arm.forEach(r => { mMap[r.arm] = r; });

    function renderLab() {
      const cfg = M_LABS[activeM];
      document.getElementById('lab-chip').textContent = cfg.chip;
      document.getElementById('lab-title').textContent = cfg.title;
      document.getElementById('lab-art-img').src = cfg.art;
      document.getElementById('lab-art-cap').textContent = cfg.artCap;
      const vBox = document.getElementById('lab-verdict');
      vBox.textContent = cfg.verdict;
      vBox.className = cfg.warn ? 'excerpt warn' : 'excerpt';

      const kWrap = document.getElementById('lab-kpis');
      kWrap.innerHTML = cfg.kpis.map(([val, sub, lbl, tone]) => `
        <div class="kpi-item">
          <div class="kpi-val accent-${tone}">${val}</div>
          <div class="kpi-sub">${sub}</div>
          <div class="kpi-lbl">${lbl}</div>
        </div>
      `).join('');

      drawLabChart();
    }

    function drawLabChart() {
      const { ctx, w, h } = prepCanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      const pad = { l: 58, r: 24, t: 28, b: 36 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;

      if (activeM === 'M1') {
        const cats = [
          { lbl: '日均成交 (手)', a: mMap.baseline_dfb.avg_vol, b: mMap.term_dense_monthly.avg_vol, max: 1500, fmt: v => Math.round(v) },
          { lbl: '跨期簿量 (千手)', a: mMap.baseline_dfb.spread_vol / 1000, b: mMap.term_dense_monthly.spread_vol / 1000, max: 360, fmt: v => v.toFixed(0) + 'k' },
          { lbl: '远端零成 (%)', a: mMap.baseline_dfb.far_zvol_pct, b: mMap.term_dense_monthly.far_zvol_pct, max: 65, fmt: v => v.toFixed(1) + '%' },
          { lbl: '曲线价差 (¢)', a: mMap.baseline_dfb.curve_spread * 100, b: mMap.term_dense_monthly.curve_spread * 100, max: 9, fmt: v => v.toFixed(2) + '¢' },
          { lbl: '蝶式畸变 (天)', a: mMap.baseline_dfb.bfly_gt_50c, b: mMap.term_dense_monthly.bfly_gt_50c, max: 18, fmt: v => v + 'd' },
        ];
        const gw = cw / cats.length, bw = Math.min(34, gw * 0.28);
        cats.forEach((c, i) => {
          const cx = pad.l + (i + 0.5) * gw;
          const ha = (c.a / c.max) * ch, hb = (c.b / c.max) * ch;
          ctx.fillStyle = PAL.teal; ctx.fillRect(cx - bw - 3, pad.t + ch - ha, bw, ha);
          ctx.fillStyle = PAL.rust; ctx.fillRect(cx + 3, pad.t + ch - hb, bw, hb);
          ctx.font = 'bold 10.5px var(--mono)'; ctx.textAlign = 'center';
          ctx.fillStyle = PAL.teal; ctx.fillText(c.fmt(c.a), cx - bw / 2 - 3, pad.t + ch - ha - 6);
          ctx.fillStyle = PAL.rust; ctx.fillText(c.fmt(c.b), cx + bw / 2 + 3, pad.t + ch - hb - 6);
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.fillText(c.lbl, cx, h - 10);
        });
        ctx.font = '11px var(--sans)'; ctx.textAlign = 'left';
        ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l, 8, 10, 10); ctx.fillStyle = PAL.ink2; ctx.fillText('基准：2 连月 + 8 季月', pad.l + 15, 17);
        ctx.fillStyle = PAL.rust; ctx.fillRect(pad.l + 165, 8, 10, 10); ctx.fillStyle = PAL.ink2; ctx.fillText('M1 对照：24 连月（对比 CME 36 连月）', pad.l + 180, 17);
      } else if (activeM === 'M2') {
        // Real 4-arm NC_LEV_HIGH cash trajectory across 2023-2026!
        const ts = DATA.ts, N = ts.d.length;
        const maxV = Math.max(...ts.lev_cash_none, ...ts.lev_cash_repo, ...ts.lev_cash_im, ...ts.lev_cash_loose, 36);
        const xOf = i => pad.l + (i / (N - 1)) * cw;
        const yOf = v => pad.t + (1 - Math.max(0, v) / maxV) * ch;
        [0, 10, 20, 30].forEach(yv => {
          const y = yOf(yv);
          ctx.strokeStyle = PAL.grid; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
          ctx.fillStyle = PAL.ink3; ctx.font = '10.5px var(--mono)'; ctx.textAlign = 'right';
          ctx.fillText(`$${yv}M`, pad.l - 7, y + 4);
        });
        const series = [
          { arr: ts.lev_cash_none, col: PAL.rust, lw: 1.8, dash: [4, 3], lbl: '纯现金 none (破产)' },
          { arr: ts.lev_cash_im, col: PAL.slate, lw: 1.6, dash: [2, 2], lbl: '仅抵 IM (11追保/破产)' },
          { arr: ts.lev_cash_loose, col: PAL.gold, lw: 1.7, dash: [], lbl: '宽松 92% IM/85% MM (反噬破产)' },
          { arr: ts.lev_cash_repo, col: PAL.teal, lw: 2.6, dash: [], lbl: 'IM+VM 仓单回购 (0破产获救!)' },
        ];
        series.forEach(s => {
          ctx.save(); ctx.setLineDash(s.dash); ctx.strokeStyle = s.col; ctx.lineWidth = s.lw;
          ctx.beginPath();
          s.arr.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
          ctx.stroke(); ctx.restore();
        });
        ctx.font = '10.5px var(--sans)'; ctx.textAlign = 'left';
        series.forEach((s, idx) => {
          const lx = pad.l + idx * (cw / 4);
          ctx.fillStyle = s.col; ctx.fillRect(lx, 8, 10, 3);
          ctx.fillStyle = PAL.ink2; ctx.fillText(s.lbl, lx + 14, 14);
        });
        ctx.font = '11px var(--mono)'; ctx.textAlign = 'center'; ctx.fillStyle = PAL.ink3;
        ['2023', '2024', '2025', '2026'].forEach((yr, idx) => ctx.fillText(yr, pad.l + (idx + 0.5) / 4 * cw, h - 10));
      } else if (activeM === 'M3') {
        const arms = [
          { k: 'cot_realtime', lbl: 'T+0 实时披露', col: PAL.rust },
          { k: 'baseline_dfb', lbl: 'T+3 延迟匿名（帕累托最优）', col: PAL.teal },
          { k: 'cot_opaque', lbl: '完全黑箱', col: PAL.gold },
        ];
        const metrics = [
          { lbl: '猎手盈亏 ($M)', fn: r => r.pred_pnl / 1e6, min: -2, max: 4.5, fmt: v => `${v >= 0 ? '+' : ''}${v.toFixed(2)}M` },
          { lbl: '猎手夏普', fn: r => r.pred_sharpe, min: -1, max: 2.3, fmt: v => v.toFixed(2) },
          { lbl: '做市商盈亏 ($M)', fn: r => r.mm_pnl / 1e6, min: 0, max: 6.0, fmt: v => `+${v.toFixed(2)}M` },
          { lbl: '套利机构盈亏 ($M)', fn: r => r.arb_pnl / 1e6, min: 0, max: 11.5, fmt: v => `+${v.toFixed(2)}M` },
        ];
        const gw = cw / metrics.length, bw = Math.min(28, gw * 0.23);
        metrics.forEach((m, mi) => {
          const cx = pad.l + (mi + 0.5) * gw;
          const zeroY = pad.t + (1 - (0 - m.min) / (m.max - m.min)) * ch;
          ctx.strokeStyle = 'rgba(236,238,242,0.18)';
          ctx.beginPath(); ctx.moveTo(cx - gw * 0.42, zeroY); ctx.lineTo(cx + gw * 0.42, zeroY); ctx.stroke();
          arms.forEach((a, ai) => {
            const val = m.fn(mMap[a.k]);
            const yv = pad.t + (1 - (val - m.min) / (m.max - m.min)) * ch;
            const bx = cx + (ai - 1) * (bw + 4) - bw / 2;
            ctx.fillStyle = a.col;
            ctx.fillRect(bx, Math.min(zeroY, yv), bw, Math.abs(yv - zeroY));
            ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
            ctx.fillText(m.fmt(val), bx + bw / 2, val >= 0 ? yv - 5 : yv + 12);
          });
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'center';
          ctx.fillText(m.lbl, cx, h - 10);
        });
        ctx.font = '11px var(--sans)'; ctx.textAlign = 'left';
        arms.forEach((a, idx) => {
          const lx = pad.l + idx * 195;
          ctx.fillStyle = a.col; ctx.fillRect(lx, 8, 10, 10);
          ctx.fillStyle = PAL.ink2; ctx.fillText(a.lbl, lx + 14, 17);
        });
      } else if (activeM === 'M4') {
        const arms = [
          { k: 'baseline_dfb', lbl: 'CF_g 折算统一篮子（最优）', col: PAL.teal },
          { k: 'multigen_split', lbl: '按代际拆合约 (Split)', col: PAL.gold },
          { k: 'multigen_naive', lbl: '静态 50/50 粗暴合并 (Naive)', col: PAL.rust },
        ];
        const metrics = [
          { lbl: '日均成交 (手)', fn: r => r.avg_vol, min: 0, max: 1500, fmt: v => Math.round(v) },
          { lbl: '跟踪误差 ($/hr)', fn: r => r.idx_spot_abs_diff, min: 0, max: 0.62, fmt: v => '$' + v.toFixed(3) },
          { lbl: '远端零成 (%)', fn: r => r.far_zvol_pct, min: 0, max: 65, fmt: v => v.toFixed(1) + '%' },
          { lbl: '云厂总盈亏 ($M)', fn: r => r.nc_tot_pnl / 1e6, min: -44, max: 10, fmt: v => `${v >= 0 ? '+' : ''}${v.toFixed(1)}M` },
        ];
        const gw = cw / metrics.length, bw = Math.min(28, gw * 0.23);
        metrics.forEach((m, mi) => {
          const cx = pad.l + (mi + 0.5) * gw;
          const zeroY = pad.t + (1 - (0 - m.min) / (m.max - m.min)) * ch;
          ctx.strokeStyle = 'rgba(236,238,242,0.18)';
          ctx.beginPath(); ctx.moveTo(cx - gw * 0.42, zeroY); ctx.lineTo(cx + gw * 0.42, zeroY); ctx.stroke();
          arms.forEach((a, ai) => {
            const val = m.fn(mMap[a.k]);
            const yv = pad.t + (1 - (val - m.min) / (m.max - m.min)) * ch;
            const bx = cx + (ai - 1) * (bw + 4) - bw / 2;
            ctx.fillStyle = a.col;
            ctx.fillRect(bx, Math.min(zeroY, yv), bw, Math.abs(yv - zeroY));
            ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
            ctx.fillText(m.fmt(val), bx + bw / 2, val >= 0 ? yv - 5 : yv + 12);
          });
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'center';
          ctx.fillText(m.lbl, cx, h - 10);
        });
        ctx.font = '11px var(--sans)'; ctx.textAlign = 'left';
        arms.forEach((a, idx) => {
          const lx = pad.l + idx * 215;
          ctx.fillStyle = a.col; ctx.fillRect(lx, 8, 10, 10);
          ctx.fillStyle = PAL.ink2; ctx.fillText(a.lbl, lx + 14, 17);
        });
      } else if (activeM === 'M5') {
        const ts = DATA.ts, N = ts.d.length;
        const minY = -980, maxY = 120;
        const xOf = i => pad.l + (i / (N - 1)) * cw;
        const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * ch;
        [0, -250, -500, -750, -900].forEach(yv => {
          const y = yOf(yv);
          ctx.strokeStyle = yv === 0 ? 'rgba(236,238,242,0.28)' : PAL.grid;
          ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
          ctx.fillStyle = PAL.ink3; ctx.font = '10.5px var(--mono)'; ctx.textAlign = 'right';
          ctx.fillText(`${yv} bps`, pad.l - 7, y + 4);
        });
        // Weak gov spikes
        ctx.fillStyle = 'rgba(196,116,116,0.38)';
        const y0 = yOf(0);
        ts.m5_weak_bps.forEach((v, i) => {
          if (Math.abs(v) > 1) {
            const x = xOf(i), y = yOf(v);
            ctx.fillRect(x - 1.5, Math.min(y0, y), 3, Math.abs(y - y0));
          }
        });
        ctx.strokeStyle = PAL.rust; ctx.lineWidth = 1.6;
        ctx.beginPath();
        ts.m5_weak_bps.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
        ctx.stroke();

        // CORTEX 4-pillar line (flat 0.00 bps!)
        ctx.strokeStyle = PAL.teal; ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(w - pad.r, y0); ctx.stroke();

        ctx.font = '11px var(--sans)'; ctx.textAlign = 'left';
        ctx.fillStyle = PAL.rust; ctx.fillRect(pad.l, 8, 10, 10); ctx.fillStyle = PAL.ink2; ctx.fillText('弱治理：9/78 自主拉抬+扣卡（最大 +832.5 bps）', pad.l + 15, 17);
        ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l + 305, 8, 10, 10); ctx.fillStyle = PAL.ink2; ctx.fillText('CORTEX 四支柱：0/78 自主威慑（0.00 bps）', pad.l + 320, 17);
        ctx.font = '11px var(--mono)'; ctx.textAlign = 'center'; ctx.fillStyle = PAL.ink3;
        ['2023', '2024', '2025', '2026'].forEach((yr, idx) => ctx.fillText(yr, pad.l + (idx + 0.5) / 4 * cw, h - 10));
      }
    }

    document.querySelectorAll('#m-lab-tabs button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#m-lab-tabs button').forEach(b => b.classList.remove('active-teal', 'active-gold', 'active-rust'));
        const m = btn.dataset.m;
        btn.classList.add(m === 'M5' ? 'active-rust' : (m === 'M2' ? 'active-teal' : 'active-gold'));
        activeM = m;
        renderLab();
      });
    });

    // Populate 12-Arm Full Matrix Table
    const tbody = document.getElementById('matrix12-body');
    const LABELS = {
      baseline_dfb: ['DFB 基准', '基准'],
      nodfb: ['No-DFB 对照', '因果'],
      term_dense_monthly: ['M1 24连月', 'M1'],
      warehouse_im_only: ['M2 仓单仅IM', 'M2'],
      warehouse_im_plus_vm_repo: ['M2 仓单+回购', 'M2'],
      warehouse_loose: ['M2 宽松仓单', 'M2'],
      cot_realtime: ['M3 实时COT', 'M3'],
      cot_opaque: ['M3 黑箱COT', 'M3'],
      multigen_split: ['M4 拆代合约', 'M4'],
      multigen_naive: ['M4 粗暴合并', 'M4'],
      manip_weak_gov: ['M5 弱治理', 'M5'],
      manip_cortex_gov: ['M5 四支柱', 'M5'],
    };
    if (tbody) {
      tbody.innerHTML = DATA.master_12arm.map(r => {
        const [name, grp] = LABELS[r.arm] || [r.arm, ''];
        const cls = (r.arm === 'warehouse_im_plus_vm_repo' || r.arm === 'manip_cortex_gov') ? 'good-row'
          : (r.arm === 'multigen_naive' || r.arm === 'manip_weak_gov' || r.arm === 'nodfb') ? 'highlight-row' : '';
        return `<tr class="${cls}">
          <td><b>${name}</b> <span class="chip" style="margin-left:4px;">${grp}</span></td>
          <td class="num">${r.avg_vol.toFixed(1)}</td>
          <td class="num">$${r.curve_spread.toFixed(4)}</td>
          <td class="num">${r.far_zvol_pct.toFixed(1)}%</td>
          <td class="num">${r.scarcity_days_450}d</td>
          <td class="num">${r.total_liqs}</td>
          <td class="num">${r.nc_bankrupt_cnt}云 / ${r.lab_bankrupt_cnt}研</td>
          <td class="num" style="color:${r.nc_tot_pnl >= 0 ? 'var(--teal)' : 'var(--rust)'}">${fmtSignedM(r.nc_tot_pnl / 1e6)}</td>
          <td class="num" style="color:${r.lab_tot_pnl >= 0 ? 'var(--teal)' : 'var(--rust)'}">${fmtSignedM(r.lab_tot_pnl / 1e6)}</td>
          <td class="num" style="color:${r.mm_pnl >= 0 ? 'var(--teal)' : 'var(--rust)'}">${fmtSignedM(r.mm_pnl / 1e6)}</td>
        </tr>`;
      }).join('');
    }

    renderLab();
    window.addEventListener('resize', drawLabChart);
  }

  // =========================================================================
  // 6. ACT 5: 19-INSTITUTION LEDGER + RETAIL + CHEAP TALK + IFRS 9 + RUMORS
  // =========================================================================
  function initMicroSection() {
    let roleFilter = 'all', regime = 'baseline_dfb';
    const tbody = document.getElementById('ledger-body');
    const roleGroups = {
      hedgers: new Set(['NEOCLOUD', 'AI_LAB']),
      liq: new Set(['MARKET_MAKER', 'ARBITRAGEUR']),
      spec: new Set(['MACRO_FUND', 'CTA', 'PREDATOR']),
    };
    const roleNames = {
      NEOCLOUD: '算力云厂', AI_LAB: 'AI 实验室', MARKET_MAKER: '做市商',
      ARBITRAGEUR: '套利机构', MACRO_FUND: '宏观基金', CTA: '趋势 CTA', PREDATOR: '逼空猎手',
    };

    function renderLedger() {
      if (!tbody) return;
      const rows = DATA.ledgers[regime] || DATA.ledgers.baseline_dfb;
      const filtered = roleFilter === 'all' ? rows : rows.filter(r => roleGroups[roleFilter].has(r.role));
      tbody.innerHTML = filtered.map(r => {
        const isHedger = r.role === 'NEOCLOUD' || r.role === 'AI_LAB';
        const status = r.bankrupt
          ? '<span class="chip rust">资不抵债破产</span>'
          : (r.redemp > 0 ? `<span class="chip gold">${r.redemp} 次赎回</span>`
            : (r.wh_repo_m > 0 ? `<span class="chip teal">回购护航存续</span>` : '<span class="chip teal">全周期存续</span>'));
        return `<tr class="${r.bankrupt ? 'highlight-row' : ''}">
          <td><b style="font-family:var(--mono);">${r.id}</b></td>
          <td>${roleNames[r.role] || r.role}</td>
          <td class="num" style="color:${r.fut_m >= 0 ? 'var(--teal)' : 'var(--rust)'}">${fmtSignedM(r.fut_m)}</td>
          <td class="num">${isHedger ? fmtSignedM(r.phys_m) : '—'}</td>
          <td class="num" style="color:${r.tot_m >= 0 ? 'var(--ink)' : 'var(--rust)'}">${fmtSignedM(r.tot_m)}</td>
          <td class="num">${r.dd_pct.toFixed(1)}%</td>
          <td class="num">${r.cred.toFixed(2)}</td>
          <td>${status}</td>
        </tr>`;
      }).join('');
    }
    document.querySelectorAll('#ledger-filter button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#ledger-filter button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active'); roleFilter = btn.dataset.f; renderLedger();
      });
    });
    document.querySelectorAll('#ledger-regime button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#ledger-regime button').forEach(b => b.classList.remove('active-teal'));
        btn.classList.add('active-teal'); regime = btn.dataset.r; renderLedger();
      });
    });
    renderLedger();

    // Retail 6 Archetypes Canvas
    const rCanvas = document.getElementById('retail-canvas');
    function drawRetail() {
      if (!rCanvas) return;
      const { ctx, w, h } = prepCanvas(rCanvas);
      ctx.clearRect(0, 0, w, h);
      const fb = DATA.retail.fb.archetypes, no = DATA.retail.no.archetypes;
      const pad = { l: 44, r: 16, t: 26, b: 44 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const minY = -72, maxY = 80;
      const yOf = v => pad.t + (1 - (v - minY) / (maxY - minY)) * ch;
      [-60, -30, 0, 30, 60].forEach(v => {
        const y = yOf(v);
        ctx.strokeStyle = v === 0 ? 'rgba(236,238,242,0.30)' : PAL.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.font = '10px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`${v}%`, pad.l - 6, y + 3.5);
      });
      const gw = cw / fb.length, bw = Math.min(24, gw * 0.30);
      const y0 = yOf(0);
      fb.forEach((a, i) => {
        const cx = pad.l + (i + 0.5) * gw;
        const y1 = yOf(a.roi_pct), y2 = yOf(no[i].roi_pct);
        ctx.fillStyle = PAL.teal; ctx.fillRect(cx - bw - 2, Math.min(y0, y1), bw, Math.abs(y1 - y0));
        ctx.fillStyle = PAL.slate; ctx.fillRect(cx + 2, Math.min(y0, y2), bw, Math.abs(y2 - y0));
        ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
        ctx.fillStyle = PAL.teal; ctx.fillText(`${a.roi_pct > 0 ? '+' : ''}${a.roi_pct.toFixed(0)}%`, cx - bw / 2 - 2, a.roi_pct >= 0 ? y1 - 4 : y1 + 11);
        ctx.fillStyle = PAL.ink2; ctx.font = '10px var(--sans)';
        ctx.fillText(a.zh.slice(0, 5), cx, h - 22);
        ctx.fillStyle = PAL.ink3; ctx.font = '9.5px var(--mono)';
        ctx.fillText(`n=${a.n}`, cx, h - 8);
      });
      ctx.font = '10.5px var(--sans)'; ctx.textAlign = 'left';
      ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('DFB 基准', pad.l + 13, 15);
      ctx.fillStyle = PAL.slate; ctx.fillRect(pad.l + 82, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('No-DFB 对照', pad.l + 95, 15);
    }

    // 155 Cheap Talk Credibility Reversal
    const ctCanvas = document.getElementById('cheaptalk-canvas');
    function drawCT() {
      if (!ctCanvas) return;
      const { ctx, w, h } = prepCanvas(ctCanvas);
      ctx.clearRect(0, 0, w, h);
      const rows = [...DATA.cheap_talk.fb.by_agent].sort((a, b) => b.final_cred - a.final_cred);
      const pad = { l: 108, r: 92, t: 22, b: 22 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const rh = ch / rows.length;
      const xOf = v => pad.l + v * cw;

      const x78 = xOf(0.78);
      ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = 'rgba(200,169,126,0.65)';
      ctx.beginPath(); ctx.moveTo(x78, pad.t); ctx.lineTo(x78, h - pad.b); ctx.stroke(); ctx.restore();
      ctx.fillStyle = PAL.gold; ctx.font = '10px var(--mono)'; ctx.textAlign = 'center';
      ctx.fillText('初始 0.78', x78, pad.t - 6);

      rows.forEach((r, i) => {
        const y = pad.t + i * rh + rh * 0.18, bh = rh * 0.64;
        const col = r.role === 'AI_LAB' ? PAL.teal : (r.role === 'NEOCLOUD' ? PAL.rust : PAL.gold);
        ctx.fillStyle = col;
        ctx.fillRect(pad.l, y, r.final_cred * cw, bh);
        ctx.fillStyle = PAL.ink2; ctx.font = '10px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(r.id, pad.l - 7, y + bh * 0.74);
        ctx.fillStyle = PAL.ink; ctx.textAlign = 'left';
        ctx.fillText(`${r.final_cred.toFixed(2)} (${r.n}次)`, pad.l + r.final_cred * cw + 6, y + bh * 0.74);
      });
    }

    // Recalculated v4.3 IFRS 9 Canvas
    const ifrsCanvas = document.getElementById('ifrs-canvas');
    function drawIFRS() {
      if (!ifrsCanvas) return;
      const { ctx, w, h } = prepCanvas(ifrsCanvas);
      ctx.clearRect(0, 0, w, h);
      const pad = { l: 44, r: 16, t: 28, b: 30 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const slots = ['M1 (21d)', 'M2 (42d)', 'Q1 (63d)', 'Q2 (126d)'];
      const s1 = DATA.ifrs9.baseline_dfb.spot_index.map(x => x.r2_pct);
      const s2 = DATA.ifrs9.warehouse_im_plus_vm_repo.spot_index.map(x => x.r2_pct);
      const s3 = DATA.ifrs9.multigen_naive.spot_true.map(x => x.r2_pct);
      const yOf = v => pad.t + (1 - (v - 45) / 55) * ch;
      [50, 60, 70, 80, 90].forEach(v => {
        const y = yOf(v);
        ctx.strokeStyle = v === 80 ? 'rgba(196,116,116,0.75)' : PAL.grid;
        ctx.save(); if (v === 80) ctx.setLineDash([5, 3]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke(); ctx.restore();
        ctx.fillStyle = v === 80 ? PAL.rust : PAL.ink3; ctx.font = '10px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`${v}%`, pad.l - 6, y + 3.5);
      });
      const gw = cw / 4, bw = Math.min(22, gw * 0.24);
      slots.forEach((sl, i) => {
        const cx = pad.l + (i + 0.5) * gw;
        [[s1[i], PAL.teal, -1], [s2[i], PAL.gold, 0], [s3[i], PAL.rust, 1]].forEach(([val, col, off]) => {
          const bx = cx + off * (bw + 3) - bw / 2, yv = yOf(val);
          ctx.fillStyle = col; ctx.fillRect(bx, yv, bw, pad.t + ch - yv);
          ctx.font = 'bold 9px var(--mono)'; ctx.textAlign = 'center'; ctx.fillText(`${val.toFixed(0)}%`, bx + bw / 2, yv - 4);
        });
        ctx.fillStyle = PAL.ink2; ctx.font = '10.5px var(--mono)'; ctx.textAlign = 'center';
        ctx.fillText(sl, cx, h - 10);
      });
      ctx.font = '10px var(--sans)'; ctx.textAlign = 'left';
      ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('DFB基准', pad.l + 13, 15);
      ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l + 75, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('M2仓单回购', pad.l + 88, 15);
      ctx.fillStyle = PAL.rust; ctx.fillRect(pad.l + 165, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('M4粗暴合并(物理)', pad.l + 178, 15);
    }

    // 8 Roll-Adjusted Rumors Canvas
    const rumCanvas = document.getElementById('rumor-canvas');
    function drawRumors() {
      if (!rumCanvas) return;
      const { ctx, w, h } = prepCanvas(rumCanvas);
      ctx.clearRect(0, 0, w, h);
      const rows = DATA.rumors;
      const pad = { l: 44, r: 16, t: 24, b: 44 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const minY = -6.5, maxY = 3.5;
      const yOf = v => pad.t + (1 - (Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * ch;
      [-5, -2.5, 0, 2.5].forEach(v => {
        const y = yOf(v);
        ctx.strokeStyle = v === 0 ? 'rgba(236,238,242,0.30)' : PAL.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = PAL.ink3; ctx.font = '10px var(--mono)'; ctx.textAlign = 'right';
        ctx.fillText(`${v}%`, pad.l - 6, y + 3.5);
      });
      const gw = cw / rows.length, bw = Math.min(18, gw * 0.28), y0 = yOf(0);
      rows.forEach((r, i) => {
        const cx = pad.l + (i + 0.5) * gw;
        const ym = yOf(r.m1_d1_pct), ys = yOf(r.spot_d5_pct);
        ctx.fillStyle = PAL.gold; ctx.fillRect(cx - bw - 1.5, Math.min(y0, ym), bw, Math.abs(ym - y0));
        ctx.fillStyle = PAL.teal; ctx.fillRect(cx + 1.5, Math.min(y0, ys), bw, Math.abs(ys - y0));
        ctx.fillStyle = PAL.ink2; ctx.font = '9.5px var(--sans)'; ctx.textAlign = 'center';
        ctx.fillText(r.label.slice(0, 6), cx, h - 22);
        ctx.fillStyle = PAL.ink3; ctx.font = '9px var(--mono)';
        ctx.fillText(r.date.slice(2, 7), cx, h - 8);
      });
      ctx.font = '10px var(--sans)'; ctx.textAlign = 'left';
      ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('M1 次日情绪偏离 (剔除换月)', pad.l + 13, 15);
      ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l + 185, 7, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('真实现货 5 日变化', pad.l + 198, 15);
    }

    drawRetail(); drawCT(); drawIFRS(); drawRumors();
    window.addEventListener('resize', () => { drawRetail(); drawCT(); drawIFRS(); drawRumors(); });
  }

  // =========================================================================
  // 7. ACT 6: DEEPSEEK-R1 CHAIN-OF-THOUGHT (CoT) OBSERVATORY
  // =========================================================================
  function initCoTObservatory() {
    const depthCanvas = document.getElementById('cot-depth-canvas');
    const dnaCanvas = document.getElementById('cot-dna-canvas');
    let dnaMode = 'tenor';
    const roleZh = {
      MACRO_FUND: '宏观基金', PREDATOR: '逼空猎手', NEOCLOUD: '算力云厂',
      AI_LAB: 'AI 实验室', CTA: '趋势 CTA', KOL: '舆论 KOL', RISK_OFFICER: '危机风控官'
    };

    function drawDepth() {
      if (!depthCanvas) return;
      const { ctx, w, h } = prepCanvas(depthCanvas);
      ctx.clearRect(0, 0, w, h);
      const rows = DATA.cot_anatomy.by_role;
      const pad = { l: 84, r: 96, t: 22, b: 24 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const rh = ch / rows.length, maxT = 20500;
      rows.forEach((r, i) => {
        const y = pad.t + i * rh + rh * 0.2, bh = rh * 0.6;
        const wr = (r.avg_reason / maxT) * cw, wj = (r.avg_json / maxT) * cw;
        ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l, y, wr, bh);
        ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l + wr, y, Math.max(3, wj), bh);
        ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'right';
        ctx.fillText(roleZh[r.role] || r.role, pad.l - 8, y + bh * 0.72);
        ctx.fillStyle = PAL.ink; ctx.font = 'bold 10px var(--mono)'; ctx.textAlign = 'left';
        ctx.fillText(`${r.avg_reason.toLocaleString()} (${r.reason_share_pct}%)`, pad.l + wr + wj + 7, y + bh * 0.72);
      });
      ctx.font = '10px var(--sans)'; ctx.textAlign = 'left';
      ctx.fillStyle = PAL.teal; ctx.fillRect(pad.l, 5, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('内部思维链 Reasoning Tokens', pad.l + 13, 13);
      ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l + 185, 5, 9, 9); ctx.fillStyle = PAL.ink2; ctx.fillText('可见 JSON 指令', pad.l + 198, 13);
    }

    function drawDNA() {
      if (!dnaCanvas) return;
      const { ctx, w, h } = prepCanvas(dnaCanvas);
      ctx.clearRect(0, 0, w, h);
      const roles = ['NEOCLOUD', 'AI_LAB', 'MACRO_FUND', 'CTA', 'PREDATOR'];
      const dna = DATA.cot_anatomy.dna_fb;
      const pad = { l: 84, r: 22, t: 28, b: 26 };
      const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
      const rh = ch / roles.length;

      if (dnaMode === 'tenor') {
        const cols = [PAL.rust, PAL.gold, PAL.teal, '#4B7F8C', '#334E5E'];
        const keys = ['M1', 'M2', 'Q1', 'Q2', 'Q3'];
        roles.forEach((rl, i) => {
          const y = pad.t + i * rh + rh * 0.2, bh = rh * 0.6;
          let x = pad.l;
          keys.forEach((k, ki) => {
            const pct = dna[rl].tenors[k];
            const bw = (pct / 100) * cw;
            ctx.fillStyle = cols[ki]; ctx.fillRect(x, y, bw, bh);
            if (pct >= 12) {
              ctx.fillStyle = '#0A0D12'; ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
              ctx.fillText(`${pct.toFixed(0)}%`, x + bw / 2, y + bh * 0.68);
            }
            x += bw;
          });
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'right';
          ctx.fillText(roleZh[rl], pad.l - 8, y + bh * 0.7);
        });
        ctx.font = '10px var(--mono)'; ctx.textAlign = 'left';
        keys.forEach((k, ki) => {
          ctx.fillStyle = cols[ki]; ctx.fillRect(pad.l + ki * 56, 7, 9, 9);
          ctx.fillStyle = PAL.ink2; ctx.fillText(k, pad.l + ki * 56 + 13, 15);
        });
      } else if (dnaMode === 'risk') {
        roles.forEach((rl, i) => {
          const y = pad.t + i * rh + rh * 0.2, bh = rh * 0.6;
          const d = dna[rl];
          let x = pad.l;
          [[d.def_pct, PAL.rust], [d.neu_pct, PAL.slate], [d.opp_pct, PAL.teal]].forEach(([pct, col]) => {
            const bw = (pct / 100) * cw;
            ctx.fillStyle = col; ctx.fillRect(x, y, bw, bh);
            if (pct >= 12) {
              ctx.fillStyle = '#0A0D12'; ctx.font = 'bold 9.5px var(--mono)'; ctx.textAlign = 'center';
              ctx.fillText(`${pct.toFixed(0)}%`, x + bw / 2, y + bh * 0.68);
            }
            x += bw;
          });
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'right';
          ctx.fillText(roleZh[rl], pad.l - 8, y + bh * 0.7);
        });
        ctx.font = '10px var(--sans)'; ctx.textAlign = 'left';
        [['防守 DEF', PAL.rust], ['中性 NEU', PAL.slate], ['机会 OPP', PAL.teal]].forEach(([t, c], ki) => {
          ctx.fillStyle = c; ctx.fillRect(pad.l + ki * 86, 7, 9, 9);
          ctx.fillStyle = PAL.ink2; ctx.fillText(t, pad.l + ki * 86 + 13, 15);
        });
      } else {
        roles.forEach((rl, i) => {
          const y = pad.t + i * rh + rh * 0.22, bh = rh * 0.56;
          const pct = dna[rl].iceberg_pct;
          const bw = (pct / 100) * cw;
          ctx.fillStyle = PAL.gold; ctx.fillRect(pad.l, y, bw, bh);
          ctx.fillStyle = PAL.ink2; ctx.font = '11px var(--sans)'; ctx.textAlign = 'right';
          ctx.fillText(roleZh[rl], pad.l - 8, y + bh * 0.72);
          ctx.fillStyle = PAL.ink; ctx.font = 'bold 10.5px var(--mono)'; ctx.textAlign = 'left';
          ctx.fillText(`${pct.toFixed(1)}% 冰山/隐身下单`, pad.l + bw + 8, y + bh * 0.72);
        });
      }
    }

    document.querySelectorAll('#dna-seg button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#dna-seg button').forEach(b => b.classList.remove('active-teal'));
        btn.classList.add('active-teal'); dnaMode = btn.dataset.dna; drawDNA();
      });
    });

    // 8 Authentic Verbatim DeepSeek-R1 Cases
    const cases = DATA.cot_anatomy.cases;
    const seg = document.getElementById('case-seg');
    const grid = document.getElementById('case-grid');
    if (seg && grid && cases.length) {
      seg.innerHTML = cases.map((c, idx) =>
        `<button class="${idx === 0 ? 'active-rust' : ''}" data-idx="${idx}">${c.tag.split('·')[0].trim()} · ${c.agent_id.replace('NC_GIANT_LOW', '云巨头').replace('NC_LEV_HIGH', '高杠杆云').replace('PREDATOR_APEX', '猎手').replace('NC_MID_CONS', '稳健云').replace('LAB_FRONTIER', '前沿Lab').replace('RISK_ARB_DESK', '风控官')}</button>`
      ).join('');

      function renderCase(i) {
        const c = cases[i];
        const actKV = [
          ['实验臂', c.arm],
          ['日期 / 触发', `${c.date} · ${c.trigger}`],
          ['主体角色', `${c.agent_id} (${c.role})`],
          ['内部思维链', `${c.reasoning_tokens.toLocaleString()} tokens`],
          ['姿态 / 拆单', `${c.risk_mode} / ${c.execution_style}`],
          ['目标套保 / 方向', `${c.target_ratio}`],
        ];
        if (c.giant_action) actKV.push(['巨头动作', `skew=${c.giant_action.spot_quote_skew}, wh=${c.giant_action.capacity_withholding}`]);
        if (c.predator_mode && c.predator_mode !== 'STAND_ASIDE') actKV.push(['猎手战术', c.predator_mode]);
        if (c.risk_override) actKV.push(['风控干预', `spread ${c.risk_override.spread_mult}x · halt ${(c.risk_override.halted_slots || []).join(',')}`]);
        if (c.capex_adjustment) actKV.push(['资本开支调节', `${c.capex_adjustment > 0 ? '+' : ''}${c.capex_adjustment}`]);
        if (c.demand_adjustment) actKV.push(['实体需求调节', `${c.demand_adjustment > 0 ? '+' : ''}${c.demand_adjustment}`]);

        grid.innerHTML = `
          <div class="case-col">
            <span class="chip gold">${c.tag}</span>
            <b style="font-size:1.02rem;line-height:1.38;">${c.zh_title}</b>
            <p style="font-size:0.84rem;color:var(--ink-2);">${c.zh_summary}</p>
            <div style="margin-top:6px;">
              ${actKV.map(([k, v]) => `<div class="case-kv"><span>${k}</span><b>${v}</b></div>`).join('')}
            </div>
          </div>
          <div class="case-col">
            <span class="chip teal">VERBATIM RATIONALE · v4.3 原始推演摘要（英文原录）</span>
            <div class="code-box" style="flex:1;">${c.rationale}</div>
          </div>
          <div class="case-col">
            <span class="chip rust">EPISODIC MEMORY · 写入永久复盘记忆库</span>
            <div class="case-lesson">${c.memory_lesson || '—'}</div>
            <div style="font-size:0.79rem;color:var(--ink-3);margin-top:8px;">
              该记忆条目会自动注入该机构下一次唤醒的私有上下文，使其真正记住过往盈亏、违约预警与对手盘模式。
            </div>
          </div>
        `;
      }
      seg.querySelectorAll('button').forEach(btn => {
        btn.addEventListener('click', () => {
          seg.querySelectorAll('button').forEach(b => b.classList.remove('active-rust'));
          btn.classList.add('active-rust');
          renderCase(Number(btn.dataset.idx));
        });
      });
      renderCase(0);
    }

    drawDepth(); drawDNA();
    window.addEventListener('resize', () => { drawDepth(); drawDNA(); });
  }

  // =========================================================================
  // 8. ACT 7: LIVE CX-CUI CALCULATOR + BIPARTITE DELIVERY SOLVER
  // =========================================================================
  function initRulebookTools() {
    const GPUS = {
      H100: { raw: 2.35, cf: 1.00, tdp: 0.70 },
      H200: { raw: 2.95, cf: 1.28, tdp: 0.70 },
      B200: { raw: 5.20, cf: 2.34, tdp: 1.00 },
      B300: { raw: 6.45, cf: 2.92, tdp: 1.20 },
    };
    let curGpu = 'B200';
    const slider = document.getElementById('elec-slider');
    function updateCUI() {
      if (!slider) return;
      const e = parseFloat(slider.value);
      const g = GPUS[curGpu];
      const adj = 1.25 * g.tdp * (e - 0.08);
      const norm = (g.raw - adj) / g.cf;
      document.getElementById('cui-elec-val').textContent = `$${e.toFixed(2)} / kWh`;
      document.getElementById('cui-raw').textContent = `$${g.raw.toFixed(2)}/hr`;
      document.getElementById('cui-adj').textContent = `${adj >= 0 ? '-' : '+'}$${Math.abs(adj).toFixed(3)}`;
      document.getElementById('cui-cf').textContent = `${g.cf.toFixed(2)}×`;
      document.getElementById('cui-out').textContent = `$${norm.toFixed(2)}`;
    }
    document.querySelectorAll('#gpu-select button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#gpu-select button').forEach(b => b.classList.remove('active-teal'));
        btn.classList.add('active-teal'); curGpu = btn.dataset.gpu; updateCUI();
      });
    });
    if (slider) { slider.addEventListener('input', updateCUI); updateCUI(); }

    // Bipartite SVG Solver
    const svg = document.getElementById('bipartite-svg');
    const bpMsg = document.getElementById('bp-msg');
    function renderBipartite(opt) {
      if (!svg) return;
      const buyers = [
        { y: 46, name: 'LAB_FRONTIER', sub: '宿主机房：美西 A 区' },
        { y: 112, name: 'LAB_INFERENCE', sub: '宿主机房：美东 B 区' },
        { y: 178, name: 'LAB_VIDEO', sub: '宿主机房：北欧 C 区' },
      ];
      const sellers = [
        { y: 46, name: 'NC_GIANT_LOW', sub: '可用仓单：美西 A 区' },
        { y: 112, name: 'NC_MID_CONS', sub: '可用仓单：美东 B 区' },
        { y: 178, name: 'NC_SPEC_SMALL', sub: '可用仓单：北欧 C 区' },
      ];
      const edges = opt
        ? [[0, 0, '$0 原位零迁移', '#6DA8B5', 460, 36], [1, 1, '$0 原位零迁移', '#6DA8B5', 460, 102], [2, 2, '$0 原位零迁移', '#6DA8B5', 460, 168]]
        : [[0, 2, '跨洲迁移 $420k', '#C47474', 515, 148], [1, 0, '跨云出口 $310k', '#C47474', 415, 62], [2, 1, '跨洲迁移 $385k', '#C47474', 415, 178]];

      svg.innerHTML = `
        ${edges.map(([bi, si, lbl, col, mx, my]) => {
          const y1 = buyers[bi].y, y2 = sellers[si].y;
          return `
            <path d="M 275 ${y1} C 380 ${y1}, 540 ${y2}, 645 ${y2}" fill="none" stroke="${col}" stroke-width="${opt ? 2.6 : 2.1}" stroke-dasharray="${opt ? '' : '6 4'}" opacity="0.9"/>
            <rect x="${mx - 64}" y="${my - 11}" width="128" height="20" rx="10" fill="#0A0D12" stroke="${col}" stroke-width="0.9"/>
            <text x="${mx}" y="${my + 3}" text-anchor="middle" fill="${col}" font-size="11" font-family="var(--mono)">${lbl}</text>
          `;
        }).join('')}
        ${buyers.map(b => `
          <rect x="20" y="${b.y - 22}" width="255" height="44" rx="10" fill="#11161F" stroke="rgba(109,168,181,0.4)"/>
          <text x="36" y="${b.y - 3}" fill="#ECEEF2" font-size="12" font-weight="700" font-family="var(--mono)">${b.name}</text>
          <text x="36" y="${b.y + 13}" fill="#8B96A8" font-size="10.5">${b.sub}</text>
        `).join('')}
        ${sellers.map(s => `
          <rect x="645" y="${s.y - 22}" width="255" height="44" rx="10" fill="#11161F" stroke="rgba(200,169,126,0.4)"/>
          <text x="661" y="${s.y - 3}" fill="#ECEEF2" font-size="12" font-weight="700" font-family="var(--mono)">${s.name}</text>
          <text x="661" y="${s.y + 13}" fill="#8B96A8" font-size="10.5">${s.sub}</text>
        `).join('')}
      `;
      bpMsg.style.color = opt ? '#6DA8B5' : '#D49A9A';
      bpMsg.textContent = opt
        ? '二分图最小迁移求解器优先将每家实验室匹配至原位宿主机房（或 EFP 原位续约），全行业总跨云迁移损耗直降为 $0。'
        : '传统随机抽签配对把三家实验室全部分配至跨区/跨云机房，数 PB 训练检查点搬迁产生约 $1.12M 额外出口流量与停机成本。';
    }
    document.querySelectorAll('#bp-seg button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#bp-seg button').forEach(b => b.classList.remove('active-rust', 'active-teal'));
        const isOpt = btn.dataset.bp === 'opt';
        btn.classList.add(isOpt ? 'active-teal' : 'active-rust');
        renderBipartite(isOpt);
      });
    });
    renderBipartite(false);
  }

  // =========================================================================
  // 9. LIGHTBOX + SCROLL NAVIGATION + PROGRESS BAR
  // =========================================================================
  function initNavigationAndLightbox() {
    const lb = document.getElementById('lightbox');
    const lbImg = document.getElementById('lightbox-img');
    const lbCap = document.getElementById('lightbox-cap');
    document.querySelectorAll('.fig-card').forEach(card => {
      card.addEventListener('click', () => {
        lbImg.src = card.dataset.src;
        lbCap.textContent = card.dataset.cap;
        lb.classList.add('open');
      });
    });
    if (lb) lb.addEventListener('click', () => lb.classList.remove('open'));
    window.addEventListener('keydown', e => { if (e.key === 'Escape' && lb) lb.classList.remove('open'); });

    const acts = Array.from(document.querySelectorAll('section.act'));
    const dockBtns = Array.from(document.querySelectorAll('.dock-item'));
    const fill = document.getElementById('progress-fill');
    const hudCh = document.getElementById('hud-chapter');

    dockBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const el = document.getElementById(btn.dataset.target);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    });

    function onScroll() {
      const st = window.scrollY;
      const dh = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const prog = Math.max(0, Math.min(1, st / dh));
      bgState.scrollProg = prog;
      if (fill) fill.style.width = `${prog * 100}%`;

      let current = acts[0];
      const mid = st + window.innerHeight * 0.32;
      for (const a of acts) {
        if (a.offsetTop <= mid) current = a;
      }
      if (current) {
        if (hudCh) hudCh.textContent = current.dataset.label || '';
        dockBtns.forEach(b => b.classList.toggle('active', b.dataset.target === current.id));
      }
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  // Boot all modules cleanly
  window.addEventListener('DOMContentLoaded', () => {
    initWebGLBackdrop();
    init3DSurface();
    initDiorama();
    initPromptSandwich();
    initMacroCinema();
    initCausalAndCobweb();
    initInstitutionalLab();
    initMicroSection();
    initCoTObservatory();
    initRulebookTools();
    initNavigationAndLightbox();
  });
})();
