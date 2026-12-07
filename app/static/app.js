/* FishTrack frontend controller */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const el = {
    video: $('video'), stage: $('stage'), canvas: $('calCanvas'),
    placeholder: $('stagePlaceholder'), calHint: $('calHint'),
    statusDot: $('statusDot'), statusText: $('statusText'), fpsText: $('fpsText'), timeText: $('timeText'),
    sourceTag: $('sourceTag'), frameInfo: $('frameInfo'),
    cameraSelect: $('cameraSelect'), refreshCameras: $('refreshCameras'), sourceInput: $('sourceInput'),
    startBtn: $('startBtn'), stopBtn: $('stopBtn'), demoBtn: $('demoBtn'), resetBtn: $('resetBtn'), exportBtn: $('exportBtn'),
    tankWidth: $('tankWidth'), tankHeight: $('tankHeight'),
    calStatus: $('calStatus'), calStartBtn: $('calStartBtn'), calApplyBtn: $('calApplyBtn'),
    calCancelBtn: $('calCancelBtn'), calClearBtn: $('calClearBtn'), calPointInfo: $('calPointInfo'),
    confSlider: $('confSlider'), confValue: $('confValue'), modelPath: $('modelPath'),
    modelReloadBtn: $('modelReloadBtn'), modelInfo: $('modelInfo'),
    sumActive: $('sumActive'), sumTotal: $('sumTotal'), sumDistance: $('sumDistance'), sumSpeed: $('sumSpeed'),
    sumResets: $('sumResets'),
    fishTable: $('fishTable'), logLine: $('logLine'), toast: $('toast'), snapshotBtn: $('snapshotBtn'),
  };

  const ctx = el.canvas.getContext('2d');
  let calMode = false;
  let calPoints = [];
  let toastTimer = null;
  let lastSource = null;

  /* ------------------------------------------------------------- helpers */
  async function api(path, options = {}) {
    const opt = { ...options };
    if (opt.body && typeof opt.body !== 'string') {
      opt.body = JSON.stringify(opt.body);
      opt.headers = { 'Content-Type': 'application/json', ...(opt.headers || {}) };
    }
    const res = await fetch(path, opt);
    let data;
    try { data = await res.json(); } catch (_) { data = { detail: res.statusText }; }
    if (!res.ok) throw new Error(data.detail || `请求失败 ${res.status}`);
    return data;
  }

  function log(msg) { el.logLine.textContent = msg; }
  function toast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2600);
  }

  function imgRect() {
    const s = el.stage.getBoundingClientRect();
    const nw = el.video.naturalWidth || 16, nh = el.video.naturalHeight || 9;
    const scale = Math.min(s.width / nw, s.height / nh);
    const w = nw * scale, h = nh * scale;
    return { left: (s.width - w) / 2, top: (s.height - h) / 2, width: w, height: h };
  }

  function resizedCanvas() {
    const r = el.stage.getBoundingClientRect();
    el.canvas.width = Math.max(1, Math.round(r.width));
    el.canvas.height = Math.max(1, Math.round(r.height));
  }

  /* -------------------------------------------------------- calibration UI */
  function drawCalPoints() {
    resizedCanvas();
    ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
    if (!calPoints.length) return;
    const r = imgRect();
    const pts = calPoints.map(p => ({ x: r.left + p[0] * r.width, y: r.top + p[1] * r.height }));
    ctx.strokeStyle = '#ffd54a'; ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
    if (pts.length === 4) ctx.closePath();
    ctx.stroke();
    pts.forEach((p, i) => {
      ctx.fillStyle = '#ffd54a'; ctx.beginPath(); ctx.arc(p.x, p.y, 8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#101b2b'; ctx.font = 'bold 11px sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(i + 1), p.x, p.y);
    });
  }

  function enterCalibration() {
    if (!lastSource) { toast('请先启动视频源'); return; }
    calMode = true; calPoints = [];
    el.canvas.classList.add('active');
    el.calHint.classList.remove('hidden');
    el.calApplyBtn.disabled = true;
    el.calCancelBtn.disabled = false;
    el.calPointInfo.textContent = '请依次点击 4 个角点（左上 → 右上 → 右下 → 左下）';
    drawCalPoints();
    log('标定模式：等待选取角点');
  }

  function exitCalibration(clear) {
    calMode = false;
    el.canvas.classList.remove('active');
    el.calHint.classList.add('hidden');
    el.calApplyBtn.disabled = true;
    el.calCancelBtn.disabled = true;
    if (clear) { calPoints = []; drawCalPoints(); }
  }

  el.canvas.addEventListener('click', (ev) => {
    if (!calMode || calPoints.length >= 4) return;
    const r = imgRect();
    if (r.width <= 0 || r.height <= 0) return;
    const box = el.stage.getBoundingClientRect();
    const x = (ev.clientX - box.left - r.left) / r.width;
    const y = (ev.clientY - box.top - r.top) / r.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) { toast('请在视频画面内点击'); return; }
    calPoints.push([+x.toFixed(4), +y.toFixed(4)]);
    drawCalPoints();
    const names = ['左上', '右上', '右下', '左下'];
    el.calPointInfo.textContent = calPoints.map((p, i) => `${names[i]}(${(p[0]*100).toFixed(1)}%, ${(p[1]*100).toFixed(1)}%)`).join('  ');
    if (calPoints.length === 4) {
      el.calApplyBtn.disabled = false;
      el.calHint.innerHTML = '四角已选取，点击 <b>应用标定</b> 完成';
      log('四角点已就绪');
    }
  });

  el.calStartBtn.onclick = enterCalibration;
  el.calCancelBtn.onclick = () => { exitCalibration(true); el.calPointInfo.textContent = '已取消标定'; drawCalPoints(); };
  el.calApplyBtn.onclick = async () => {
    if (calPoints.length !== 4) return;
    const width = parseFloat(el.tankWidth.value), height = parseFloat(el.tankHeight.value);
    if (!(width > 0) || !(height > 0)) { toast('请输入有效的鱼缸尺寸'); return; }
    try {
      await api('/api/calibration', { method: 'POST', body: { width_cm: width, height_cm: height, corners: calPoints } });
      exitCalibration(false);
      toast('标定成功，已开始按真实距离累计');
      log('标定完成');
    } catch (e) { toast(e.message); }
  };
  el.calClearBtn.onclick = async () => {
    try { await api('/api/calibration', { method: 'DELETE' }); calPoints = []; drawCalPoints(); toast('已清除标定'); }
    catch (e) { toast(e.message); }
  };

  /* --------------------------------------------------------- source control */
  async function refreshCameras() {
    try {
      const data = await api('/api/cameras');
      const cams = data.cameras || [];
      el.cameraSelect.innerHTML = cams.length
        ? cams.map(c => `<option value="${c.index}">${c.name}</option>`).join('')
        : '<option value="">未检测到摄像头（可用演示模式）</option>';
      log(`扫描到 ${cams.length} 个摄像头`);
    } catch (e) { log('摄像头扫描失败: ' + e.message); }
  }
  el.refreshCameras.onclick = refreshCameras;

  async function start(source) {
    if (!source) { toast('请选择或输入视频源'); return; }
    try {
      await api('/api/start', { method: 'POST', body: { source: String(source), loop: true, sim_count: 5 } });
      lastSource = source;
      el.placeholder.classList.add('hidden');
      el.startBtn.disabled = true; el.stopBtn.disabled = false;
      toast('视频源已启动'); log('已启动: ' + source);
    } catch (e) { toast('启动失败: ' + e.message); }
  }
  el.startBtn.onclick = () => start(el.sourceInput.value || el.cameraSelect.value);
  el.demoBtn.onclick = () => { el.sourceInput.value = 'simulate'; start('simulate'); };
  el.stopBtn.onclick = async () => {
    await api('/api/stop', { method: 'POST' });
    lastSource = null;
    el.placeholder.classList.remove('hidden');
    el.startBtn.disabled = false; el.stopBtn.disabled = true;
    toast('已停止'); log('视频源已停止');
  };
  el.resetBtn.onclick = async () => {
    await api('/api/reset', { method: 'POST' });
    toast('编号与里程已重置'); log('跟踪状态已重置');
  };
  el.exportBtn.onclick = () => { window.location.href = '/api/export'; log('导出里程数据'); };
  el.snapshotBtn.onclick = () => {
    const a = document.createElement('a');
    a.href = el.video.src; a.download = `fishtrack_${Date.now()}.jpg`;
    // MJPEG streams cannot be downloaded directly; draw the current frame instead.
    const c = document.createElement('canvas');
    c.width = el.video.naturalWidth || 800; c.height = el.video.naturalHeight || 540;
    c.getContext('2d').drawImage(el.video, 0, 0, c.width, c.height);
    a.href = c.toDataURL('image/jpeg', 0.9);
    a.click(); toast('截图已保存');
  };

  /* ----------------------------------------------------------------- params */
  el.confSlider.oninput = () => { el.confValue.textContent = (+el.confSlider.value).toFixed(2); };
  el.confSlider.onchange = async () => {
    await api('/api/params', { method: 'POST', body: { conf: +el.confSlider.value } });
    log('置信度阈值已更新');
  };
  el.modelReloadBtn.onclick = async () => {
    try {
      const info = await api('/api/model/reload', { method: 'POST', body: { path: el.modelPath.value.trim() } });
      toast(info.ready ? '模型加载成功' : ('模型加载失败: ' + info.error));
      log('模型: ' + el.modelPath.value);
    } catch (e) { toast(e.message); }
  };

  /* ------------------------------------------------------------- state poll */
  function renderFish(fish) {
    const tbody = el.fishTable.querySelector('tbody');
    if (!fish || !fish.length) {
      tbody.innerHTML = '<tr class="empty"><td colspan="7">启动视频源后，识别到的鱼将显示在这里</td></tr>';
      return;
    }
    tbody.innerHTML = fish.map(f => `
      <tr>
        <td><span class="badge" style="background:${f.color}"></span><b>${f.code}</b></td>
        <td>${f.label}</td>
        <td class="${f.active ? 'state-on' : 'state-off'}">${f.active ? '● 在线' : '○ 丢失'}</td>
        <td class="distance-strong">${f.distance_m.toFixed(3)} m <span style="color:#9aa7b5">(${f.distance_cm.toFixed(1)} cm)</span></td>
        <td>${f.speed_cm_s.toFixed(1)} cm/s</td>
        <td class="mono">${f.center[0]}, ${f.center[1]}</td>
        <td class="mono">${f.world_cm ? f.world_cm[0] + ', ' + f.world_cm[1] : '未标定'}</td>
      </tr>`).join('');
  }

  async function poll() {
    try {
      const s = await api('/api/state');
      el.statusText.textContent = s.running ? '运行中' : '未启动';
      el.statusDot.className = 'dot' + (s.running ? (s.error ? ' err' : ' on') : '');
      el.fpsText.textContent = 'FPS ' + (s.fps || '--');
      el.timeText.textContent = (s.timestamp || '').split('T')[1] || '--:--:--';
      el.sourceTag.textContent = s.source ? (s.simulator ? '演示模拟器' : s.source) : '未连接视频源';
      el.frameInfo.textContent = '帧 ' + (s.frame_index || 0);

      const cal = s.calibration || {};
      el.calStatus.textContent = cal.calibrated ? `${cal.width_cm} × ${cal.height_cm} cm` : '未标定';
      el.calStatus.className = 'tag ' + (cal.calibrated ? 'ok' : 'warn');

      const m = s.model || {};
      el.modelInfo.textContent = m.ready
        ? `已加载 · 类别: ${Object.values(m.classes || {}).join(', ')} · 鱼类类别ID: ${(m.fish_class_ids || []).join(', ')}`
        : ('未就绪 · ' + (m.error || ''));

      const sum = s.summary || {};
      el.sumActive.textContent = sum.active_fish || 0;
      el.sumTotal.textContent = sum.total_fish || 0;
      el.sumDistance.textContent = ((sum.total_distance_cm || 0) / 100).toFixed(2);
      el.sumSpeed.textContent = (sum.average_speed_cm_s || 0).toFixed(1);
      el.sumResets.textContent = sum.auto_resets || 0;
      if (sum.overflow_warning && !sum.cooldown) {
        el.statusText.textContent = '鱼数超限·即将重启';
        el.statusDot.className = 'dot err';
        log(`警告：检测到 ${sum.active_fish} 条鱼，超过上限 ${sum.max_fish}，即将重启跟踪`);
      }
      renderFish(s.fish || []);

      if (s.params && el.confSlider.value != s.params.conf) {
        el.confSlider.value = s.params.conf; el.confValue.textContent = (+s.params.conf).toFixed(2);
      }
    } catch (_) { /* server not ready */ }
  }

  /* ------------------------------------------------------------------- init */
  window.addEventListener('resize', drawCalPoints);
  refreshCameras();
  poll();
  setInterval(poll, 700);
})();
