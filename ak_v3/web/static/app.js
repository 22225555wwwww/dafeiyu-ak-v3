(() => {
  'use strict';

  const SCREEN_W = 1280;
  const SCREEN_H = 720;
  const SWIPE_THRESHOLD_PX = 18;
  const STREAM_PREF_KEY = 'dafeiyu_v3_stream_mode';
  const RECENT_DIR_KEY = 'dafeiyu_v3_recent_directives';
  const MAX_RENDERED_EVENTS = 160;

  const $ = (id) => document.getElementById(id);

  // DOM references
  const stageContainer = $('stageContainer');
  const screenCanvas = $('screenCanvas');
  const screenCtx = screenCanvas.getContext('2d', { alpha: false });
  const screenImg = $('screenImg');
  const overlayCanvas = $('overlayCanvas');
  const overlayCtx = overlayCanvas.getContext('2d');

  const phasePill = $('phasePill');
  const phaseText = $('phaseText');
  const modelBadge = $('modelBadge');
  const maaModeBadge = $('maaModeBadge');
  const adbBadge = $('adbBadge');
  const adbText = $('adbText');
  const streamModeBtn = $('streamModeBtn');
  const streamBadge = $('streamBadge');
  const hudMode = $('hudMode');
  const hudCoords = $('hudCoords');
  const takeoverBadge = $('takeoverBadge');
  const streamOverlayMsg = $('streamOverlayMsg');

  const toggleVisionBtn = $('toggleVisionBtn');
  const takeoverToggle = $('takeoverToggle');
  const preemptToggle = $('preemptToggle');

  const guardBanner = $('guardBanner');
  const guardBannerTitle = $('guardBannerTitle');
  const guardBannerReason = $('guardBannerReason');

  const startAutoBtn = $('startAutoBtn');
  const startAutoLabel = $('startAutoLabel');
  const stopBtn = $('stopBtn');
  const emergencyStopBtn = $('emergencyStopBtn');
  const dispatchBtn = $('dispatchBtn');
  const queueDispatchBtn = $('queueDispatchBtn');
  const objectiveInput = $('objectiveInput');
  const stageQuickInput = $('stageQuickInput');
  const stageQuickBtn = $('stageQuickBtn');
  const stageQuickQueueBtn = $('stageQuickQueueBtn');
  const recentDirectivesRow = $('recentDirectivesRow');
  const recentDirectivesList = $('recentDirectivesList');
  const cfgContinuous = $('cfgContinuous');
  const cfgOrundumGacha = $('cfgOrundumGacha');
  const cfgGuardEnabled = $('cfgGuardEnabled');
  const cfgStrategicMode = $('cfgStrategicMode');
  const nextWakeText = $('nextWakeText');
  const cfgDailyEnabled = $('cfgDailyEnabled');
  const cfgDailyTimes = $('cfgDailyTimes');
  const saveDailyTimesBtn = $('saveDailyTimesBtn');
  const nextDailyText = $('nextDailyText');
  const runtimeCycleBadge = $('runtimeCycleBadge');
  const modeBadge = $('modeBadge');
  const currentObjectiveText = $('currentObjectiveText');
  const pendingObjectiveBadge = $('pendingObjectiveBadge');
  const objectiveCancelGroup = $('objectiveCancelGroup');
  const clearObjectiveBtn = $('clearObjectiveBtn');
  const cancelObjectiveBtn = $('cancelObjectiveBtn');
  const queuedObjectivesRow = $('queuedObjectivesRow');
  const queuedObjectivesList = $('queuedObjectivesList');
  const strategistRow = $('strategistRow');
  const strategistText = $('strategistText');
  const missionQueueRow = $('missionQueueRow');
  const missionQueueList = $('missionQueueList');
  const clearQueueBtn = $('clearQueueBtn');
  const lastStepText = $('lastStepText');
  const clearFeedBtn = $('clearFeedBtn');
  const eventFilterGroup = $('eventFilterGroup');

  const ledgerRevBadge = $('ledgerRevBadge');
  const ledgerAlertBadge = $('ledgerAlertBadge');
  const calibrateHomeBtn = $('calibrateHomeBtn');
  const reconcileStageBtn = $('reconcileStageBtn');
  const reconcileBar = $('reconcileBar');
  const reconcileStageInput = $('reconcileStageInput');
  const reconcileConfirmBtn = $('reconcileConfirmBtn');
  const reconcileCancelBtn = $('reconcileCancelBtn');
  const kpiStageCard = $('kpiStageCard');
  const kpiStageTag = $('kpiStageTag');
  const kpiStage = $('kpiStage');
  const kpiStagesMeta = $('kpiStagesMeta');
  const kpiLevel = $('kpiLevel');
  const kpiUidMeta = $('kpiUidMeta');
  const kpiSanity = $('kpiSanity');
  const kpiSanityCard = $('kpiSanityCard');
  const kpiSanityBar = $('kpiSanityBar');
  const kpiSanityTag = $('kpiSanityTag');
  const kpiLmd = $('kpiLmd');
  const kpiLmdCard = $('kpiLmdCard');
  const kpiLmdTag = $('kpiLmdTag');
  const kpiOrundum = $('kpiOrundum');
  const kpiPermitsMeta = $('kpiPermitsMeta');
  const kpiOriginite = $('kpiOriginite');
  const kpiBox = $('kpiBox');
  const kpiDepotExpMeta = $('kpiDepotExpMeta');
  const kpiCopilots = $('kpiCopilots');
  const kpiDepotStatusMeta = $('kpiDepotStatusMeta');
  const snapshotUpdated = $('snapshotUpdated');

  const sseDot = $('sseDot');
  const autoScrollToggle = $('autoScrollToggle');
  const tabEvents = $('tabEvents');
  const tabDiary = $('tabDiary');
  const tabLessons = $('tabLessons');
  const tabLedger = $('tabLedger');
  const ledgerSummaryStrip = $('ledgerSummaryStrip');
  const toastStack = $('toastStack');

  // WebCodecs detection (Chrome requires Secure Context: localhost/127.0.0.1/HTTPS)
  const supportsWebCodecs =
    typeof window.VideoDecoder !== 'undefined' &&
    typeof window.EncodedVideoChunk !== 'undefined' &&
    Boolean(screenCtx);

  let streamMode = supportsWebCodecs ? 'h264' : 'mjpeg';
  try {
    if (supportsWebCodecs && localStorage.getItem(STREAM_PREF_KEY) === 'mjpeg') {
      streamMode = 'mjpeg';
    }
  } catch (_) {}

  let visionMode = false;
  let takeoverEnabled = false;
  let streamSocket = null;
  let videoDecoder = null;
  let firstFrameTimer = null;
  let reconnectTimer = null;
  let mjpegRetryTimer = null;
  let recoveryTimer = null;
  let somRefreshTimer = null;
  let h264BackoffMs = 300;
  let mjpegBackoffMs = 800;
  let renderedFrames = 0;
  let streamFps = 0;
  let fpsMeasuredAt = performance.now();

  let pointerPos = null;
  let dragStart = null;
  let dragCurrent = null;
  let tapFlash = null;

  let activeTab = 'events';
  let eventFilter = 'all';
  let eventSource = null;
  let sseReconnectTimer = null;
  const seenEventIds = new Set();

  // ---------- Utilities ----------
  function showToast(message, kind = 'info') {
    const el = document.createElement('div');
    el.className = `toast toast-${kind}`;
    el.textContent = message;
    toastStack.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3600);
  }

  async function withBusy(btn, fn) {
    if (btn && btn.dataset.busy === '1') return;
    if (btn) {
      btn.dataset.busy = '1';
      btn.disabled = true;
    }
    try {
      return await fn();
    } finally {
      if (btn) {
        delete btn.dataset.busy;
        btn.disabled = false;
      }
    }
  }

  async function apiJson(url, options = {}) {
    let res;
    try {
      res = await fetch(url, {
        headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
        ...options,
      });
    } catch (err) {
      return { status: 0, data: { ok: false, error: err?.message || '网络连接失败' } };
    }
    let data = {};
    try {
      data = await res.json();
    } catch (_) {
      data = { ok: false, error: `HTTP ${res.status}` };
    }
    return { status: res.status, data };
  }

  function formatNumber(val) {
    if (typeof val !== 'number' || val < 0) return '—';
    return val.toLocaleString('zh-CN');
  }

  const shanghaiTimeFmt = new Intl.DateTimeFormat('zh-CN', {
    timeZone: 'Asia/Shanghai',
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

  function formatShortTime(ts) {
    if (!ts) return '';
    const str = String(ts).trim();
    const parsed = new Date(str);
    if (!Number.isNaN(parsed.getTime())) {
      return shanghaiTimeFmt.format(parsed);
    }
    const match = str.match(/(\d{2}:\d{2}:\d{2})/);
    return match ? match[1] : str.slice(0, 19);
  }

  // ---------- Live Video Pipeline (WebCodecs H.264 + Automatic MJPEG Fallback) ----------
  function updateStreamHud() {
    let label = 'MJPEG';
    if (visionMode) {
      label = 'SoM AI视野';
    } else if (streamMode === 'h264') {
      label = `H.264 ${streamFps}fps`;
    } else {
      label = supportsWebCodecs ? 'MJPEG' : 'MJPEG (LAN)';
    }
    hudMode.textContent = `${SCREEN_W}×${SCREEN_H} · ${label}`;
    hudCoords.textContent = takeoverEnabled && pointerPos ? `(${pointerPos.x}, ${pointerPos.y})` : '';
    streamBadge.textContent = streamMode === 'h264' ? `H264 ${streamFps}fps` : 'MJPEG';
    streamModeBtn.disabled = !supportsWebCodecs;
    streamModeBtn.title = supportsWebCodecs
      ? '点击切换 H.264 WebCodecs / MJPEG 传输模式'
      : '当前非安全上下文（如局域网 HTTP），已自动降级为 MJPEG 流';
    toggleVisionBtn.classList.toggle('active', visionMode);
  }

  function closeVideoDecoder() {
    const dec = videoDecoder;
    videoDecoder = null;
    if (dec && dec.state !== 'closed') {
      try { dec.close(); } catch (_) {}
    }
  }

  function stopScreenStream() {
    clearTimeout(firstFrameTimer);
    clearTimeout(reconnectTimer);
    clearTimeout(mjpegRetryTimer);
    clearTimeout(recoveryTimer);
    clearInterval(somRefreshTimer);
    firstFrameTimer = reconnectTimer = mjpegRetryTimer = recoveryTimer = somRefreshTimer = null;

    const sock = streamSocket;
    streamSocket = null;
    if (sock) {
      try { sock.close(); } catch (_) {}
    }
    closeVideoDecoder();
    screenImg.removeAttribute('src');
    renderedFrames = 0;
    streamFps = 0;
    fpsMeasuredAt = performance.now();
  }

  function fallbackToMjpeg(notice) {
    if (streamMode === 'mjpeg') return;
    streamMode = 'mjpeg';
    if (notice) showToast(notice, 'warn');
    presentScreen();
  }

  function connectH264() {
    if (document.hidden || visionMode || streamMode !== 'h264') return;
    if (!supportsWebCodecs) {
      fallbackToMjpeg();
      return;
    }

    const wsProto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const wsUrl = `${wsProto}${location.host}/ws/screen`;
    let socket;
    try {
      socket = new WebSocket(wsUrl);
    } catch (_) {
      fallbackToMjpeg();
      return;
    }

    streamSocket = socket;
    socket.binaryType = 'arraybuffer';
    let codec = 'avc1.42c029';
    let configuredCodec = '';
    let waitingForKeyframe = true;
    let timestamp = 0;
    let duration = Math.round(1000000 / 24);

    function watchForFrame(delay, notice) {
      clearTimeout(firstFrameTimer);
      firstFrameTimer = setTimeout(() => {
        if (streamSocket === socket && !document.hidden) fallbackToMjpeg(notice);
      }, delay);
    }

    watchForFrame(4500, 'H.264 首帧超时，已自动切换为 MJPEG 流');

    function configureDecoder() {
      closeVideoDecoder();
      const dec = new VideoDecoder({
        output(frame) {
          try {
            if (videoDecoder !== dec || streamSocket !== socket || document.hidden) return;
            screenCtx.drawImage(frame, 0, 0, screenCanvas.width, screenCanvas.height);
            renderedFrames += 1;
            h264BackoffMs = 300;
            streamOverlayMsg.hidden = true;
            watchForFrame(10000, 'H.264 画面停滞，已自动切换为 MJPEG 流');
          } finally {
            frame.close();
          }
        },
        error() {
          if (videoDecoder === dec && streamSocket === socket) {
            fallbackToMjpeg('WebCodecs 解码异常，已自动切换为 MJPEG 流');
          }
        },
      });
      videoDecoder = dec;
      dec.configure({ codec, optimizeForLatency: true });
      configuredCodec = codec;
    }

    socket.onmessage = ({ data }) => {
      if (streamSocket !== socket || document.hidden) return;
      const packet = new Uint8Array(data);
      if (packet.length < 2) return;
      const flag = packet[0];
      try {
        if (flag === 2) {
          const meta = JSON.parse(new TextDecoder().decode(packet.subarray(1)));
          codec = meta.codec || 'avc1.42c029';
          if (meta.fps > 0) duration = Math.round(1000000 / meta.fps);
          if (codec !== configuredCodec) waitingForKeyframe = true;
          return;
        }
        if (flag !== 0 && flag !== 1) return;
        if (flag === 0) {
          if (waitingForKeyframe || !videoDecoder) return;
          if (videoDecoder.decodeQueueSize > 3) {
            waitingForKeyframe = true;
            recoveryTimer = setTimeout(() => {
              if (streamSocket === socket) socket.close();
            }, 1000);
            return;
          }
        } else {
          clearTimeout(recoveryTimer);
          recoveryTimer = null;
          if (!videoDecoder || waitingForKeyframe || videoDecoder.decodeQueueSize > 3) {
            configureDecoder();
          }
          waitingForKeyframe = false;
        }
        videoDecoder.decode(
          new EncodedVideoChunk({
            type: flag === 1 ? 'key' : 'delta',
            timestamp,
            duration,
            data: packet.subarray(1),
          })
        );
        timestamp += duration;
      } catch (_) {
        fallbackToMjpeg();
      }
    };

    socket.onclose = () => {
      if (streamSocket !== socket) return;
      streamSocket = null;
      closeVideoDecoder();
      clearTimeout(firstFrameTimer);
      clearTimeout(recoveryTimer);
      firstFrameTimer = recoveryTimer = null;
      const delay = h264BackoffMs;
      h264BackoffMs = Math.min(5000, Math.round(h264BackoffMs * 1.8));
      reconnectTimer = setTimeout(connectH264, delay);
    };
  }

  function refreshSomImage() {
    if (!visionMode || document.hidden) return;
    screenImg.src = `/api/v3/som.jpg?t=${Date.now()}`;
  }

  function presentScreen() {
    stopScreenStream();
    const useCanvas = !visionMode && streamMode === 'h264' && supportsWebCodecs;
    screenCanvas.hidden = !useCanvas;
    screenImg.hidden = useCanvas;
    updateStreamHud();
    if (document.hidden) return;
    if (useCanvas) {
      connectH264();
    } else if (visionMode) {
      refreshSomImage();
      somRefreshTimer = setInterval(refreshSomImage, 2500);
    } else {
      mjpegBackoffMs = 800;
      screenImg.src = `/api/stream.mjpg?t=${Date.now()}`;
    }
  }

  screenImg.addEventListener('load', () => {
    mjpegBackoffMs = 800;
    streamOverlayMsg.hidden = true;
  });

  screenImg.addEventListener('error', () => {
    if (document.hidden || screenImg.hidden) return;
    clearTimeout(mjpegRetryTimer);
    const delay = mjpegBackoffMs;
    mjpegBackoffMs = Math.min(8000, Math.round(mjpegBackoffMs * 1.8));
    mjpegRetryTimer = setTimeout(() => {
      if (document.hidden || screenImg.hidden) return;
      if (visionMode) {
        refreshSomImage();
      } else if (streamMode === 'mjpeg') {
        screenImg.src = `/api/stream.mjpg?t=${Date.now()}`;
      }
    }, delay);
  });

  document.addEventListener('visibilitychange', presentScreen);
  setInterval(() => {
    if (document.hidden || visionMode || streamMode !== 'h264') return;
    const now = performance.now();
    const elapsed = Math.max(1, now - fpsMeasuredAt);
    streamFps = Math.round((renderedFrames * 1000) / elapsed);
    renderedFrames = 0;
    fpsMeasuredAt = now;
    updateStreamHud();
  }, 1000);

  // ---------- Interactive Takeover Crosshair & Drag Overlay ----------
  function eventToLogicalCoords(ev) {
    const rect = stageContainer.getBoundingClientRect();
    const rx = (ev.clientX - rect.left) / Math.max(1, rect.width);
    const ry = (ev.clientY - rect.top) / Math.max(1, rect.height);
    return {
      x: Math.max(0, Math.min(SCREEN_W - 1, Math.round(rx * SCREEN_W))),
      y: Math.max(0, Math.min(SCREEN_H - 1, Math.round(ry * SCREEN_H))),
    };
  }

  function drawOverlay() {
    overlayCtx.clearRect(0, 0, SCREEN_W, SCREEN_H);

    if (tapFlash && performance.now() - tapFlash.ts < 360) {
      const p = (performance.now() - tapFlash.ts) / 360;
      overlayCtx.save();
      overlayCtx.strokeStyle = `rgba(34, 211, 238, ${1 - p})`;
      overlayCtx.lineWidth = 3;
      overlayCtx.beginPath();
      overlayCtx.arc(tapFlash.x, tapFlash.y, 10 + p * 26, 0, Math.PI * 2);
      overlayCtx.stroke();
      overlayCtx.restore();
      requestAnimationFrame(drawOverlay);
    } else {
      tapFlash = null;
    }

    if (!takeoverEnabled) return;

    if (pointerPos) {
      const { x, y } = pointerPos;
      overlayCtx.save();
      overlayCtx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
      overlayCtx.lineWidth = 1.5;
      overlayCtx.setLineDash([6, 6]);
      overlayCtx.beginPath();
      overlayCtx.moveTo(x, 0);
      overlayCtx.lineTo(x, SCREEN_H);
      overlayCtx.moveTo(0, y);
      overlayCtx.lineTo(SCREEN_W, y);
      overlayCtx.stroke();
      overlayCtx.setLineDash([]);

      overlayCtx.strokeStyle = '#22d3ee';
      overlayCtx.lineWidth = 2;
      overlayCtx.beginPath();
      overlayCtx.arc(x, y, 8, 0, Math.PI * 2);
      overlayCtx.stroke();
      overlayCtx.restore();
    }

    if (dragStart && dragCurrent) {
      const dx = dragCurrent.x - dragStart.x;
      const dy = dragCurrent.y - dragStart.y;
      const dist = Math.hypot(dx, dy);
      overlayCtx.save();
      overlayCtx.strokeStyle = dist > SWIPE_THRESHOLD_PX ? '#22d3ee' : '#f59e0b';
      overlayCtx.fillStyle = dist > SWIPE_THRESHOLD_PX ? '#22d3ee' : '#f59e0b';
      overlayCtx.lineWidth = 3;
      overlayCtx.beginPath();
      overlayCtx.moveTo(dragStart.x, dragStart.y);
      overlayCtx.lineTo(dragCurrent.x, dragCurrent.y);
      overlayCtx.stroke();

      overlayCtx.beginPath();
      overlayCtx.arc(dragStart.x, dragStart.y, 6, 0, Math.PI * 2);
      overlayCtx.fill();

      if (dist > SWIPE_THRESHOLD_PX) {
        const angle = Math.atan2(dy, dx);
        const head = 16;
        overlayCtx.beginPath();
        overlayCtx.moveTo(dragCurrent.x, dragCurrent.y);
        overlayCtx.lineTo(
          dragCurrent.x - head * Math.cos(angle - Math.PI / 6),
          dragCurrent.y - head * Math.sin(angle - Math.PI / 6)
        );
        overlayCtx.lineTo(
          dragCurrent.x - head * Math.cos(angle + Math.PI / 6),
          dragCurrent.y - head * Math.sin(angle + Math.PI / 6)
        );
        overlayCtx.closePath();
        overlayCtx.fill();
      }
      overlayCtx.restore();
    }
  }

  async function sendManualAction(url, body, okMsg) {
    const payload = { ...body, preempt: Boolean(preemptToggle.checked) };
    const { status, data } = await apiJson(url, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    if (status === 423) {
      showToast(data.error || '设备正被占用，请先停止托管或勾选抢占', 'warn');
      return false;
    }
    if (!data.ok) {
      showToast(data.error || data.detail || '手动控制执行失败', 'error');
      return false;
    }
    if (okMsg) showToast(okMsg, 'ok');
    return true;
  }

  stageContainer.addEventListener('pointerdown', (ev) => {
    if (!takeoverEnabled || ev.button !== 0) return;
    ev.preventDefault();
    stageContainer.setPointerCapture(ev.pointerId);
    dragStart = eventToLogicalCoords(ev);
    dragCurrent = dragStart;
    pointerPos = dragStart;
    updateStreamHud();
    drawOverlay();
  });

  stageContainer.addEventListener('pointermove', (ev) => {
    if (!takeoverEnabled && !dragStart) return;
    pointerPos = eventToLogicalCoords(ev);
    if (dragStart) dragCurrent = pointerPos;
    updateStreamHud();
    drawOverlay();
  });

  stageContainer.addEventListener('pointerleave', () => {
    if (!dragStart && pointerPos) {
      pointerPos = null;
      updateStreamHud();
      drawOverlay();
    }
  });

  stageContainer.addEventListener('pointercancel', () => {
    dragStart = null;
    dragCurrent = null;
    drawOverlay();
  });

  stageContainer.addEventListener('pointerup', async (ev) => {
    if (!dragStart) return;
    const start = dragStart;
    const end = eventToLogicalCoords(ev);
    dragStart = null;
    dragCurrent = null;
    if (stageContainer.hasPointerCapture(ev.pointerId)) {
      stageContainer.releasePointerCapture(ev.pointerId);
    }
    const dist = Math.hypot(end.x - start.x, end.y - start.y);
    tapFlash = { x: end.x, y: end.y, ts: performance.now() };
    drawOverlay();

    if (dist > SWIPE_THRESHOLD_PX) {
      const dur = Math.max(180, Math.min(750, Math.round(dist * 0.9)));
      await sendManualAction('/api/swipe', {
        x1: start.x,
        y1: start.y,
        x2: end.x,
        y2: end.y,
        duration_ms: dur,
      });
    } else {
      await sendManualAction('/api/tap', { x: end.x, y: end.y });
    }
  });

  // ---------- Status, Brief & Authoritative SQLite Ledger Rendering ----------
  function renderStatus(st) {
    if (!st || typeof st !== 'object') return;
    const phase = String(st.phase || 'idle').toLowerCase();
    phaseText.textContent = phase.toUpperCase();
    phasePill.className = `status-pill phase-${phase}`;

    if (st.model) modelBadge.textContent = st.model;
    if (st.maa_mode) maaModeBadge.textContent = st.maa_mode;

    const connected = Boolean(st.device_connected);
    adbBadge.classList.toggle('chip-online', connected);
    adbBadge.classList.toggle('chip-offline', !connected);
    adbText.textContent = connected ? 'ADB 在线' : 'ADB 离线';

    runtimeCycleBadge.textContent = `Cycles ${st.cycle_count || 0} · Steps ${st.step_count || 0}`;
    const hasCustomObjective = Boolean(String(st.current_objective || '').trim());
    const hasQueued = Array.isArray(st.queued_objectives) && st.queued_objectives.length > 0;
    const isAutonomous = st.autonomous_mode !== undefined ? Boolean(st.autonomous_mode) : !hasCustomObjective;

    if (modeBadge) {
      if (!st.running && phase === 'idle') {
        modeBadge.textContent = '待命';
        modeBadge.className = 'mode-badge mode-idle';
      } else if (isAutonomous) {
        modeBadge.textContent = '全权自主';
        modeBadge.className = 'mode-badge mode-auto';
      } else {
        modeBadge.textContent = '定向指令';
        modeBadge.className = 'mode-badge mode-directive';
      }
    }

    if (startAutoBtn && startAutoLabel) {
      const autoActive = Boolean(st.running && isAutonomous && phase !== 'sleeping');
      startAutoBtn.classList.toggle('is-auto-running', autoActive);
      startAutoBtn.dataset.autoActive = autoActive ? '1' : '0';
      if (autoActive) {
        startAutoLabel.textContent = '全权自主运行中';
      } else if (st.running && isAutonomous && phase === 'sleeping') {
        startAutoLabel.textContent = '立即唤醒自主托管';
      } else if (st.running && !isAutonomous) {
        startAutoLabel.textContent = '切回全权自主（清除定向指令）';
      } else {
        startAutoLabel.textContent = '启动全权自主托管';
      }
    }

    currentObjectiveText.textContent = hasCustomObjective
      ? st.current_objective
      : (st.running ? '全权自主托管推进中（0-Token 开荒军师动态规划）' : '待命（全权自主托管就绪）');

    if (st.pending_objective) {
      pendingObjectiveBadge.hidden = false;
      pendingObjectiveBadge.textContent = `待切入: ${st.pending_objective}`;
    } else {
      pendingObjectiveBadge.hidden = true;
    }

    if (objectiveCancelGroup) {
      objectiveCancelGroup.hidden = !(hasCustomObjective || hasQueued || Boolean(st.pending_objective));
    }

    if (queuedObjectivesRow && queuedObjectivesList) {
      const qList = Array.isArray(st.queued_objectives) ? st.queued_objectives : [];
      if (qList.length > 0) {
        queuedObjectivesRow.hidden = false;
        queuedObjectivesList.textContent = '';
        qList.forEach((qText, idx) => {
          const pill = document.createElement('span');
          pill.className = 'queue-pill';
          const lbl = document.createElement('span');
          lbl.textContent = `${idx + 1}. ${String(qText).slice(0, 32)}`;
          lbl.title = String(qText);
          const rm = document.createElement('button');
          rm.type = 'button';
          rm.className = 'pill-remove-btn';
          rm.textContent = '×';
          rm.title = '从排队中移除此指令';
          rm.addEventListener('click', () => removeQueuedDirective(idx));
          pill.appendChild(lbl);
          pill.appendChild(rm);
          queuedObjectivesList.appendChild(pill);
        });
      } else {
        queuedObjectivesRow.hidden = true;
      }
    }

    if (strategistRow && strategistText) {
      const cm = st.campaign_milestone && typeof st.campaign_milestone === 'object' ? st.campaign_milestone : {};
      const cmTitle = cm.title || '';
      const cmTarget = cm.target_stage || '';
      const cmSummary = cm.summary || '';
      const pendingDecisions = Array.isArray(cm.pending_user_decisions) ? cm.pending_user_decisions : [];
      if (cmTitle || cmSummary) {
        strategistRow.hidden = false;
        const head = cmTitle ? `[${cmTitle}${cmTarget ? ` · ${cmTarget}` : ''}] ` : '';
        const warn = pendingDecisions.length ? ` ⚠ ${pendingDecisions[0]}` : '';
        strategistText.textContent = `${head}${cmSummary}${warn}`.trim();
        strategistText.title = strategistText.textContent;
      } else {
        strategistRow.hidden = true;
      }
    }

    if (missionQueueRow && missionQueueList) {
      const mItems = Array.isArray(st.mission_queue_active) ? st.mission_queue_active : [];
      if (mItems.length > 0) {
        missionQueueRow.hidden = false;
        missionQueueList.textContent = '';
        for (const it of mItems) {
          const stName = String(it.status || 'pending');
          const pill = document.createElement('span');
          pill.className = `mq-pill mq-${stName}`;
          const icon = stName === 'running' ? '▶' : (stName === 'completed' ? '✓' : (stName === 'failed' ? '✗' : (stName === 'skipped' ? '−' : '•')));
          pill.textContent = `${icon} ${it.target || it.kind}`;
          pill.title = `${it.kind} (${stName}, attempts=${it.attempts || 0})`;
          missionQueueList.appendChild(pill);
        }
        if (clearQueueBtn) {
          const hasRunning = mItems.some((it) => it.status === 'running');
          clearQueueBtn.hidden = !mItems.some((it) => it.status === 'pending' || it.status === 'running');
          clearQueueBtn.textContent = hasRunning ? '中断当前任务' : '清空队列';
        }
      } else {
        missionQueueRow.hidden = true;
      }
    }

    lastStepText.textContent = st.last_step || '—';
    nextWakeText.textContent = st.next_wake_at ? `唤醒 ${st.next_wake_at}` : '';
    if (nextDailyText) {
      nextDailyText.textContent = st.next_daily_at ? `下次日常 ${st.next_daily_at}` : '';
    }

    if (st.config && typeof st.config === 'object') {
      cfgContinuous.checked = Boolean(st.config.continuous);
      cfgOrundumGacha.checked = Boolean(st.config.allow_orundum_gacha);
      if (cfgGuardEnabled && typeof st.config.guard_enabled === 'boolean') {
        cfgGuardEnabled.checked = st.config.guard_enabled;
      }
      if (cfgStrategicMode && typeof st.config.strategic_mode === 'boolean') {
        cfgStrategicMode.checked = st.config.strategic_mode;
      }
      if (cfgDailyEnabled && typeof st.config.daily_routine_enabled === 'boolean') {
        cfgDailyEnabled.checked = st.config.daily_routine_enabled;
      }
      if (
        cfgDailyTimes &&
        Array.isArray(st.config.daily_routine_times) &&
        document.activeElement !== cfgDailyTimes
      ) {
        cfgDailyTimes.value = st.config.daily_routine_times.join(', ');
      }
    }

    const guard = st.guard || {};
    const showBanner = Boolean(guard.halted) || phase === 'paused_login' || phase === 'paused_guard';
    guardBanner.hidden = !showBanner;
    if (showBanner) {
      if (phase === 'paused_login') {
        guardBannerTitle.textContent = '检测到登录 / 验证页面，已自动暂停';
        guardBannerReason.textContent = guard.halt_reason || '请开启人工接管完成登录验证后，点击解除或恢复托管。';
      } else {
        guardBannerTitle.textContent = '安全护栏已停机 (GUARD HALTED)';
        guardBannerReason.textContent = guard.halt_reason || '触发语义安全拦截，确认画面安全后可解除停机。';
      }
    }
  }

  function applyFreshTag(el, cardEl, text, quarantinedList, fieldKey) {
    if (!el) return;
    const isWarn = quarantinedList.includes(fieldKey) || String(text).includes('隔离') || String(text).includes('陈旧');
    el.textContent = text || '待核';
    el.className = `fresh-tag ${isWarn ? 'is-warn' : (String(text).startsWith('实测') || String(text).startsWith('推算') ? 'is-verified' : '')}`;
    if (cardEl) cardEl.classList.toggle('kpi-warn', isWarn);
  }

  function renderBrief(brief) {
    if (!brief || typeof brief !== 'object') return;
    const snap = brief.snapshot || {};
    kpiStage.textContent = snap.current_main_stage || '—';
    kpiLevel.textContent = typeof snap.doctor_level === 'number' && snap.doctor_level >= 0 ? `Lv.${snap.doctor_level}` : '—';

    const cur = snap.sanity_cur;
    const max = snap.sanity_max;
    if (typeof cur === 'number' && cur >= 0) {
      kpiSanity.textContent = typeof max === 'number' && max > 0 ? `${cur} / ${max}` : String(cur);
      const pct = typeof max === 'number' && max > 0 ? Math.min(100, Math.round((cur / max) * 100)) : 0;
      kpiSanityBar.style.width = `${pct}%`;
      kpiSanityBar.classList.toggle('is-overflow', typeof max === 'number' && max > 0 && cur > max);
    } else {
      kpiSanity.textContent = '—';
      kpiSanityBar.style.width = '0%';
      kpiSanityBar.classList.remove('is-overflow');
    }

    kpiLmd.textContent = formatNumber(snap.lmd);
    kpiOrundum.textContent = formatNumber(snap.orundum);
    if (kpiOriginite) kpiOriginite.textContent = formatNumber(snap.originite);
    kpiBox.textContent = typeof brief.box_count === 'number' ? `${brief.box_count}` : '0';
    kpiCopilots.textContent = typeof brief.local_copilots_count === 'number' ? `${brief.local_copilots_count}` : '0';
    if (snap.updated_at) {
      snapshotUpdated.textContent = `更新 ${formatShortTime(snap.updated_at)}`;
    }
  }

  function renderLedger(data) {
    if (!data || !data.available) return;
    const b = data.brief || {};
    const dep = data.depot || {};
    const qFields = Array.isArray(b.quarantined_fields) ? b.quarantined_fields : [];

    if (ledgerRevBadge) {
      ledgerRevBadge.textContent = `账本 #${data.revision ?? 0} · E${data.account_epoch ?? 1}`;
      ledgerRevBadge.classList.add('synced');
    }
    if (ledgerAlertBadge) {
      ledgerAlertBadge.hidden = qFields.length === 0;
      if (qFields.length > 0) {
        ledgerAlertBadge.textContent = `隔离: ${qFields.join(', ')}`;
      }
    }

    if (kpiStagesMeta) {
      kpiStagesMeta.textContent = `3★ ${b.verified_3star_count ?? 0} · 代理 ${b.auto_deploy_count ?? 0}`;
    }
    if (kpiUidMeta) {
      kpiUidMeta.textContent = data.account_fingerprint
        ? `UID ${data.account_fingerprint}`
        : (data.server || 'CN_Official');
    }

    applyFreshTag(kpiSanityTag, kpiSanityCard, b.sanity_tag || '待核', qFields, 'sanity_max');
    applyFreshTag(kpiLmdTag, kpiLmdCard, b.lmd_tag || '待核', qFields, 'lmd');

    const stSrc = String(b.stage_source || '').trim();
    const stTagRaw = String(b.stage_tag || '待核').trim();
    let stBadgeText = stTagRaw;
    if (stTagRaw.includes('陈旧')) {
      stBadgeText = '陈旧待校准';
    } else if (stSrc === 'legacy_migrated') {
      stBadgeText = '旧档迁移';
    } else if (stSrc === 'web_console_manual') {
      stBadgeText = '手动修正';
    } else if (stSrc.startsWith('hud_roi') || stSrc.startsWith('passive_hud')) {
      stBadgeText = '首页实测';
    }
    applyFreshTag(kpiStageTag, kpiStageCard, stBadgeText, qFields, 'current_main_stage');
    if (kpiStageTag && (stTagRaw.includes('陈旧') || stSrc === 'legacy_migrated')) {
      kpiStageTag.classList.add('is-warn');
      if (kpiStageCard && stTagRaw.includes('陈旧')) kpiStageCard.classList.add('kpi-warn');
    }

    if (kpiPermitsMeta) {
      kpiPermitsMeta.textContent = `十连 ${dep.permits_ten ?? 0} · 单抽 ${dep.permits_single ?? 0}`;
    }
    if (kpiDepotExpMeta) {
      kpiDepotExpMeta.textContent = `经验 ${formatNumber(dep.total_exp ?? 0)}`;
    }
    if (kpiDepotStatusMeta) {
      const stTxt = dep.status === 'verified'
        ? '仓库实测'
        : (dep.status === 'estimated' ? '仓库推算' : (dep.status === 'stale' ? '仓库陈旧' : '仓库待扫'));
      kpiDepotStatusMeta.textContent = dep.updated_at ? `${stTxt} ${formatShortTime(dep.updated_at)}` : stTxt;
    }

    if (tabLedger) {
      const strip = ledgerSummaryStrip;
      tabLedger.textContent = '';
      if (strip) {
        const selectors = Array.isArray(dep.selector_tickets) && dep.selector_tickets.length
          ? ` · 自选券: ${dep.selector_tickets.join(', ')}`
          : '';
        const rosStatus = (data.roster && data.roster.status) || b.roster_status || 'unknown';
        strip.textContent =
          `SQLite WAL rev=${data.revision ?? 0} · epoch=${data.account_epoch ?? 1} · `
          + `server=${data.server || 'CN_Official'} · depot=${dep.status || 'unknown'} · roster=${rosStatus}${selectors}`;
        tabLedger.appendChild(strip);
      }

      const audits = Array.isArray(data.audit) ? data.audit : [];
      if (!audits.length) {
        const empty = document.createElement('div');
        empty.className = 'feed-empty';
        empty.textContent = '账本审计记录暂无条目，发生采数、结算或拦截后将实时记账。';
        tabLedger.appendChild(empty);
        return;
      }

      for (const row of audits) {
        const dec = String(row.decision || 'committed');
        const card = document.createElement('div');
        card.className = `feed-item audit-${dec}`;

        const meta = document.createElement('div');
        meta.className = 'feed-meta';

        const badge = document.createElement('span');
        badge.className = `ev-badge ${dec === 'committed' ? 'badge-tool_result' : (dec === 'stale_marked' ? 'badge-tool_call' : 'badge-error')}`;
        badge.textContent = `${row.action || 'audit'} · ${dec}`;
        meta.appendChild(badge);

        const revPill = document.createElement('span');
        revPill.className = 'latency-pill';
        revPill.textContent = `rev ${row.revision ?? 0}`;
        meta.appendChild(revPill);

        if (row.source) {
          const srcPill = document.createElement('span');
          srcPill.className = 'latency-pill';
          srcPill.textContent = row.source;
          meta.appendChild(srcPill);
        }

        const ts = document.createElement('span');
        ts.className = 'ev-time';
        ts.textContent = formatShortTime(row.ts);
        meta.appendChild(ts);
        card.appendChild(meta);

        const body = document.createElement('div');
        body.className = 'ev-summary';
        body.textContent = row.reason || JSON.stringify(row.payload || {});
        card.appendChild(body);
        tabLedger.appendChild(card);
      }
    }
  }

  // ---------- Live Feeds (SSE Events, Diary, Lessons) ----------
  const KIND_LABEL = {
    thought: '思考',
    tool_call: '工具',
    tool_result: '结果',
    reflex: '反射',
    diary: '战报',
    guard: '安全',
    error: '错误',
    phase: '阶段',
    system: '系统',
  };

  function buildEventNode(ev) {
    const kind = ev.kind || 'system';
    const detail = ev.detail && typeof ev.detail === 'object' ? ev.detail : {};
    const item = document.createElement('div');
    item.className = `feed-item kind-${kind}`;

    const meta = document.createElement('div');
    meta.className = 'feed-meta';

    const badge = document.createElement('span');
    badge.className = `ev-badge badge-${kind}`;
    if (kind === 'tool_result' && detail.ok === false) badge.classList.add('fail');
    badge.textContent = KIND_LABEL[kind] || kind;
    meta.appendChild(badge);

    if (typeof detail.tool === 'string' && detail.tool) {
      const toolTag = document.createElement('span');
      toolTag.className = 'latency-pill';
      toolTag.textContent = detail.tool;
      meta.appendChild(toolTag);
    }

    if (typeof detail.latency_ms === 'number' && detail.latency_ms >= 0) {
      const lat = document.createElement('span');
      lat.className = 'latency-pill';
      lat.textContent = `${Math.round(detail.latency_ms)}ms`;
      meta.appendChild(lat);
    }

    const changedFlag =
      typeof detail.changed === 'boolean'
        ? detail.changed
        : typeof detail.visual_changed === 'boolean'
          ? detail.visual_changed
          : null;
    if (changedFlag !== null) {
      const delta = document.createElement('span');
      delta.className = `delta-pill ${changedFlag ? 'delta-changed' : 'delta-same'}`;
      delta.textContent = changedFlag ? '画面已变' : '无变化';
      meta.appendChild(delta);
    }

    const timeEl = document.createElement('span');
    timeEl.className = 'ev-time';
    timeEl.textContent = formatShortTime(ev.timestamp);
    meta.appendChild(timeEl);
    item.appendChild(meta);

    const summary = document.createElement('div');
    summary.className = 'ev-summary';
    summary.textContent = ev.summary || '';
    item.appendChild(summary);

    const extra = { ...detail };
    delete extra.latency_ms;
    delete extra.changed;
    delete extra.visual_changed;
    delete extra.tool;
    delete extra.ok;
    const extraKeys = Object.keys(extra);
    if (extraKeys.length > 0) {
      const detEl = document.createElement('div');
      detEl.className = 'ev-detail';
      const raw = JSON.stringify(extra);
      detEl.textContent = raw.length > 260 ? `${raw.slice(0, 260)}…` : raw;
      item.appendChild(detEl);
    }

    return item;
  }

  function appendRuntimeEvent(ev) {
    if (!ev || typeof ev !== 'object') return;
    if (ev.id && seenEventIds.has(ev.id)) return;
    if (ev.id) {
      seenEventIds.add(ev.id);
      if (seenEventIds.size > 2000) {
        const oldest = seenEventIds.values().next().value;
        if (oldest !== undefined) seenEventIds.delete(oldest);
      }
    }

    const empty = tabEvents.querySelector('.feed-empty');
    if (empty) empty.remove();

    const node = buildEventNode(ev);
    node.hidden = !matchesEventFilter(ev.kind || 'system');
    tabEvents.appendChild(node);
    while (tabEvents.children.length > MAX_RENDERED_EVENTS) {
      tabEvents.removeChild(tabEvents.firstChild);
    }
    if (autoScrollToggle.checked && activeTab === 'events') {
      tabEvents.scrollTop = tabEvents.scrollHeight;
    }

    if (visionMode && (ev.kind === 'tool_result' || ev.kind === 'reflex')) {
      refreshSomImage();
    }
    if (ev.kind === 'diary') {
      loadDiary();
    }
  }

  function matchesEventFilter(kind) {
    if (eventFilter === 'all') return true;
    if (eventFilter === 'thought') return kind === 'thought' || kind === 'diary' || kind === 'phase';
    if (eventFilter === 'tool') return kind === 'tool_call' || kind === 'tool_result';
    if (eventFilter === 'reflex') return kind === 'reflex';
    if (eventFilter === 'alert') return kind === 'system' || kind === 'error' || kind === 'guard';
    return true;
  }

  function applyEventFilter() {
    tabEvents.querySelectorAll('.feed-item').forEach((item) => {
      const m = item.className.match(/kind-([a-z_]+)/);
      const kind = m ? m[1] : 'system';
      item.hidden = !matchesEventFilter(kind);
    });
  }

  function renderEmptyFeed(container, text) {
    container.textContent = '';
    const div = document.createElement('div');
    div.className = 'feed-empty';
    div.textContent = text;
    container.appendChild(div);
  }

  async function loadDiary() {
    const { data } = await apiJson('/api/v3/diary?limit=20');
    const items = Array.isArray(data.diary) ? data.diary : [];
    if (!items.length) {
      renderEmptyFeed(tabDiary, '暂无大肥鱼战报，启动任务后会在此自动记录。');
      return;
    }
    tabDiary.textContent = '';
    for (const row of items.slice().reverse()) {
      const card = document.createElement('div');
      card.className = 'feed-item kind-diary';

      const meta = document.createElement('div');
      meta.className = 'feed-meta';
      const badge = document.createElement('span');
      badge.className = 'ev-badge badge-diary';
      badge.textContent = row.phase ? row.phase.toUpperCase() : '战报';
      meta.appendChild(badge);
      if (row.objective) {
        const obj = document.createElement('span');
        obj.className = 'latency-pill';
        obj.textContent = row.objective.slice(0, 36);
        meta.appendChild(obj);
      }
      const ts = document.createElement('span');
      ts.className = 'ev-time';
      ts.textContent = formatShortTime(row.timestamp);
      meta.appendChild(ts);
      card.appendChild(meta);

      const body = document.createElement('div');
      body.className = 'ev-summary';
      body.textContent = row.summary || '';
      card.appendChild(body);
      tabDiary.appendChild(card);
    }
  }

  async function loadLessons() {
    const { data } = await apiJson('/api/v3/lessons?limit=20');
    const items = Array.isArray(data.lessons) ? data.lessons : [];
    if (!items.length) {
      renderEmptyFeed(tabLessons, '暂无避坑笔记，推图复盘后会自动沉淀在此。');
      return;
    }
    tabLessons.textContent = '';
    for (const row of items) {
      const card = document.createElement('div');
      card.className = 'feed-item kind-tool_call';

      const meta = document.createElement('div');
      meta.className = 'feed-meta';
      const badge = document.createElement('span');
      badge.className = 'ev-badge badge-tool_call';
      badge.textContent = row.stage || row.topic || '通用经验';
      meta.appendChild(badge);
      if (row.stage && row.topic) {
        const topic = document.createElement('span');
        topic.className = 'latency-pill';
        topic.textContent = row.topic;
        meta.appendChild(topic);
      }
      const ts = document.createElement('span');
      ts.className = 'ev-time';
      ts.textContent = formatShortTime(row.timestamp);
      meta.appendChild(ts);
      card.appendChild(meta);

      const body = document.createElement('div');
      body.className = 'ev-summary';
      body.textContent = row.lesson || '';
      card.appendChild(body);
      tabLessons.appendChild(card);
    }
  }

  async function loadLedger() {
    const { data } = await apiJson('/api/v3/ledger');
    if (data && data.ok) {
      renderLedger(data);
    }
  }

  function connectSSE() {
    if (eventSource) {
      try { eventSource.close(); } catch (_) {}
      eventSource = null;
    }
    clearTimeout(sseReconnectTimer);
    sseDot.className = 'sse-dot';

    const es = new EventSource('/api/v3/events/stream');
    eventSource = es;

    es.onopen = () => {
      sseDot.className = 'sse-dot live';
    };

    es.addEventListener('snapshot', (ev) => {
      try {
        const snap = JSON.parse(ev.data);
        if (snap.status) renderStatus(snap.status);
        if (snap.brief) renderBrief(snap.brief);
        loadLedger();
        const list = Array.isArray(snap.events) ? snap.events : [];
        if (list.length === 0 && tabEvents.children.length === 0) {
          renderEmptyFeed(tabEvents, 'SSE 实时通道已连接，等待大肥鱼思考与动作事件...');
        } else {
          for (const item of list) appendRuntimeEvent(item);
        }
      } catch (_) {}
    });

    es.addEventListener('runtime_event', (ev) => {
      try {
        appendRuntimeEvent(JSON.parse(ev.data));
      } catch (_) {}
    });

    es.addEventListener('status', (ev) => {
      try {
        renderStatus(JSON.parse(ev.data));
      } catch (_) {}
    });

    es.addEventListener('brief', (ev) => {
      try {
        renderBrief(JSON.parse(ev.data));
        loadLedger();
      } catch (_) {}
    });

    es.onerror = () => {
      sseDot.className = 'sse-dot err';
      if (eventSource === es) {
        es.close();
        eventSource = null;
        sseReconnectTimer = setTimeout(connectSSE, 2000);
      }
    };
  }

  // ---------- Controls Wiring ----------
  streamModeBtn.addEventListener('click', () => {
    if (!supportsWebCodecs) return;
    streamMode = streamMode === 'h264' ? 'mjpeg' : 'h264';
    try { localStorage.setItem(STREAM_PREF_KEY, streamMode); } catch (_) {}
    visionMode = false;
    presentScreen();
  });

  toggleVisionBtn.addEventListener('click', () => {
    visionMode = !visionMode;
    presentScreen();
  });

  takeoverToggle.addEventListener('change', () => {
    takeoverEnabled = Boolean(takeoverToggle.checked);
    stageContainer.classList.toggle('takeover-active', takeoverEnabled);
    takeoverBadge.hidden = !takeoverEnabled;
    if (!takeoverEnabled) {
      dragStart = dragCurrent = null;
      pointerPos = null;
    }
    updateStreamHud();
    drawOverlay();
  });

  $('backBtn').addEventListener('click', () => {
    sendManualAction('/api/key', { key: '4' }, '已发送返回键 (BACK)');
  });

  $('launchBtn').addEventListener('click', () => {
    sendManualAction('/api/launch', {}, '已请求启动明日方舟');
  });

  $('captureBtn').addEventListener('click', async () => {
    const preempt = Boolean(preemptToggle.checked);
    const { status, data } = await apiJson(`/api/capture?tag=console&preempt=${preempt}`, { method: 'POST' });
    if (status === 423) {
      showToast(data.error || '设备正被占用', 'warn');
      return;
    }
    if (!data.ok) {
      showToast(data.error || data.detail || '截屏失败', 'error');
      return;
    }
    showToast(`截图已保存：${data.file}`, 'ok');
    if (visionMode) refreshSomImage();
  });

  async function refreshStatusOnce() {
    const [stRes, briefRes, ledgerRes] = await Promise.all([
      apiJson('/api/v3/status'),
      apiJson('/api/bridge/brief'),
      apiJson('/api/v3/ledger'),
    ]);
    if (stRes.data && stRes.data.ok) renderStatus(stRes.data);
    if (briefRes.data && briefRes.data.ok) renderBrief(briefRes.data);
    if (ledgerRes.data && ledgerRes.data.ok) renderLedger(ledgerRes.data);
  }

  async function stopRuntime() {
    const { data } = await apiJson('/api/v3/stop', { method: 'POST', body: '{}' });
    showToast(data.ok ? '已发送停机指令，大肥鱼托管已停止' : (data.error || '停止失败'), data.ok ? 'ok' : 'error');
    refreshStatusOnce();
  }

  emergencyStopBtn.addEventListener('click', () => withBusy(emergencyStopBtn, stopRuntime));
  stopBtn.addEventListener('click', () => withBusy(stopBtn, stopRuntime));

  $('resetGuardBtn').addEventListener('click', async () => {
    const { data } = await apiJson('/api/v3/guard/reset', { method: 'POST', body: '{}' });
    if (data.ok) {
      guardBanner.hidden = true;
      showToast('安全护栏停机已解除', 'ok');
      refreshStatusOnce();
    } else {
      showToast(data.error || '解除失败', 'error');
    }
  });

  async function switchToAutonomous() {
    if (startAutoBtn && startAutoBtn.dataset.autoActive === '1') {
      showToast('已在全权自主托管模式运行中，无需重复启动', 'info');
      return;
    }
    const { data } = await apiJson('/api/v3/start', {
      method: 'POST',
      body: JSON.stringify({ continuous: true, objective: '', preempt: true, reset_objective: true }),
    });
    if (!data.ok) {
      showToast(data.error || data.message || '切回自主托管失败', 'error');
      return;
    }
    if (cfgContinuous) cfgContinuous.checked = true;
    showToast(data.message || '已切回全权自主托管', 'ok');
    refreshStatusOnce();
  }

  async function clearActiveDirective(cancelCurrent) {
    const { data } = await apiJson('/api/v3/objective/clear', {
      method: 'POST',
      body: JSON.stringify({ cancel_current: Boolean(cancelCurrent) }),
    });
    if (!data.ok) {
      showToast(data.error || '取消指令失败', 'error');
      return;
    }
    showToast(data.message || '已取消当前定向指令', 'ok');
    refreshStatusOnce();
  }

  async function removeQueuedDirective(index) {
    const { data } = await apiJson('/api/v3/objective/remove', {
      method: 'POST',
      body: JSON.stringify({ index }),
    });
    if (!data.ok) {
      showToast(data.error || '移除排队指令失败', 'error');
      return;
    }
    showToast('已移出排队指令', 'ok');
    refreshStatusOnce();
  }

  function loadRecentDirectives() {
    try {
      const raw = localStorage.getItem(RECENT_DIR_KEY);
      const parsed = JSON.parse(raw || '[]');
      return Array.isArray(parsed) ? parsed.filter((x) => typeof x === 'string' && x.trim()) : [];
    } catch (_) {
      return [];
    }
  }

  function saveRecentDirective(text) {
    const clean = String(text || '').trim();
    if (!clean) return;
    const prev = loadRecentDirectives().filter((x) => x !== clean);
    const next = [clean, ...prev].slice(0, 5);
    try {
      localStorage.setItem(RECENT_DIR_KEY, JSON.stringify(next));
    } catch (_) {}
    renderRecentDirectives();
  }

  function renderRecentDirectives() {
    if (!recentDirectivesRow || !recentDirectivesList) return;
    const list = loadRecentDirectives();
    if (!list.length) {
      recentDirectivesRow.hidden = true;
      return;
    }
    recentDirectivesRow.hidden = false;
    recentDirectivesList.textContent = '';
    for (const item of list) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'recent-chip';
      chip.textContent = item.length > 18 ? `${item.slice(0, 18)}…` : item;
      chip.title = item;
      chip.addEventListener('click', () => {
        objectiveInput.value = item;
        objectiveInput.focus();
      });
      recentDirectivesList.appendChild(chip);
    }
  }

  async function dispatchDirective(objectiveText, { preempt }) {
    const objective = String(objectiveText || '').trim();
    if (!objective) {
      showToast('请先输入指令，或直接点击上方「启动全权自主托管」', 'warn');
      objectiveInput.focus();
      return;
    }
    const continuous = Boolean(cfgContinuous.checked);
    const { data } = await apiJson('/api/v3/start', {
      method: 'POST',
      body: JSON.stringify({ continuous, objective, preempt: Boolean(preempt) }),
    });
    if (!data.ok) {
      showToast(data.error || data.message || '指令下发失败', 'error');
      return;
    }
    saveRecentDirective(objective);
    if (objectiveInput.value.trim() === objective) {
      objectiveInput.value = '';
    }
    showToast(data.message || (preempt ? '已下发插队指令' : '已排入执行队列'), 'ok');
    refreshStatusOnce();
  }

  document.querySelectorAll('.quick-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      objectiveInput.value = btn.dataset.objective || '';
      objectiveInput.focus();
    });
  });

  if (clearObjectiveBtn) {
    clearObjectiveBtn.addEventListener('click', () => withBusy(clearObjectiveBtn, () => clearActiveDirective(false)));
  }
  if (cancelObjectiveBtn) {
    cancelObjectiveBtn.addEventListener('click', () => withBusy(cancelObjectiveBtn, () => clearActiveDirective(true)));
  }
  if (clearQueueBtn) {
    clearQueueBtn.addEventListener('click', () => withBusy(clearQueueBtn, async () => {
      const { data } = await apiJson('/api/v3/queue/clear', { method: 'POST', body: '{}' });
      showToast(data.message || (data.ok ? '已清空本地队列' : '清空失败'), data.ok ? 'ok' : 'error');
      refreshStatusOnce();
    }));
  }

  if (calibrateHomeBtn) {
    calibrateHomeBtn.addEventListener('click', () => withBusy(calibrateHomeBtn, async () => {
      await dispatchDirective('回首页双帧校准博士等级、理智与当前主线进度。', { preempt: false });
    }));
  }

  if (reconcileStageBtn && reconcileBar) {
    reconcileStageBtn.addEventListener('click', () => {
      reconcileBar.hidden = !reconcileBar.hidden;
      if (!reconcileBar.hidden && reconcileStageInput) {
        reconcileStageInput.focus();
      }
    });
  }

  if (reconcileCancelBtn && reconcileBar) {
    reconcileCancelBtn.addEventListener('click', () => {
      reconcileBar.hidden = true;
    });
  }

  async function submitReconcileStage() {
    if (!reconcileStageInput) return;
    const code = reconcileStageInput.value.trim().toUpperCase();
    if (!code) {
      showToast('请输入真实当前主线代号（如 TR-10 / 1-9）', 'warn');
      reconcileStageInput.focus();
      return;
    }
    const { data } = await apiJson('/api/v3/ledger/reconcile_stage', {
      method: 'POST',
      body: JSON.stringify({ stage_code: code }),
    });
    if (!data.ok) {
      showToast(data.error || '修正主线失败', 'error');
      return;
    }
    const ret = Array.isArray(data.retracted_stages) && data.retracted_stages.length
      ? `（已撤回矛盾通关：${data.retracted_stages.join(', ')}）`
      : '';
    showToast(`主线已修正为 ${data.current_main_stage}${ret}`, 'ok');
    reconcileStageInput.value = '';
    if (reconcileBar) reconcileBar.hidden = true;
    refreshStatusOnce();
  }

  if (reconcileConfirmBtn) {
    reconcileConfirmBtn.addEventListener('click', () => withBusy(reconcileConfirmBtn, submitReconcileStage));
  }
  if (reconcileStageInput) {
    reconcileStageInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        withBusy(reconcileConfirmBtn, submitReconcileStage);
      }
    });
  }

  if (stageQuickBtn && stageQuickInput) {
    stageQuickBtn.addEventListener('click', () => {
      const stg = stageQuickInput.value.trim().toUpperCase();
      if (!stg) {
        showToast('请输入关卡代号（如 1-9 / TR-10 / LS-2）', 'warn');
        stageQuickInput.focus();
        return;
      }
      dispatchDirective(`打 ${stg}`, { preempt: true });
      stageQuickInput.value = '';
    });
    stageQuickInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        stageQuickBtn.click();
      }
    });
  }
  if (stageQuickQueueBtn && stageQuickInput) {
    stageQuickQueueBtn.addEventListener('click', () => {
      const stg = stageQuickInput.value.trim().toUpperCase();
      if (!stg) {
        showToast('请输入关卡代号（如 1-9 / TR-10 / LS-2）', 'warn');
        stageQuickInput.focus();
        return;
      }
      dispatchDirective(`打 ${stg}`, { preempt: false });
      stageQuickInput.value = '';
    });
  }

  dispatchBtn.addEventListener('click', () => withBusy(dispatchBtn, () => dispatchDirective(objectiveInput.value, { preempt: true })));

  if (queueDispatchBtn) {
    queueDispatchBtn.addEventListener('click', () => withBusy(queueDispatchBtn, () => dispatchDirective(objectiveInput.value, { preempt: false })));
  }

  objectiveInput.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && (ev.metaKey || ev.ctrlKey)) {
      ev.preventDefault();
      withBusy(dispatchBtn, () => dispatchDirective(objectiveInput.value, { preempt: true }));
    }
  });

  startAutoBtn.addEventListener('click', () => withBusy(startAutoBtn, switchToAutonomous));

  document.querySelectorAll('.filter-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      eventFilter = btn.dataset.filter || 'all';
      document.querySelectorAll('.filter-pill').forEach((b) => b.classList.toggle('active', b === btn));
      applyEventFilter();
    });
  });

  if (clearFeedBtn) {
    clearFeedBtn.addEventListener('click', () => {
      // Preserve seenEventIds so SSE reconnects do not resurrect cleared events
      renderEmptyFeed(tabEvents, '已清屏，等待新的思考与动作事件...');
    });
  }

  async function pushConfig(patch, label) {
    const { data } = await apiJson('/api/v3/config', {
      method: 'POST',
      body: JSON.stringify(patch),
    });
    if (data.ok) {
      showToast(`${label}已更新`, 'ok');
      return true;
    }
    showToast(data.detail || data.error || '配置保存失败', 'error');
    return false;
  }

  cfgContinuous.addEventListener('change', async () => {
    const ok = await pushConfig({ continuous: Boolean(cfgContinuous.checked) }, '持续推进开关');
    if (!ok) refreshStatusOnce();
  });

  cfgOrundumGacha.addEventListener('change', async () => {
    const ok = await pushConfig({ allow_orundum_gacha: Boolean(cfgOrundumGacha.checked) }, '合成玉抽卡授权');
    if (!ok) refreshStatusOnce();
  });

  if (cfgGuardEnabled) {
    cfgGuardEnabled.addEventListener('change', async () => {
      const ok = await pushConfig({ guard_enabled: Boolean(cfgGuardEnabled.checked) }, '安全闸门');
      if (!ok) refreshStatusOnce();
    });
  }

  if (cfgStrategicMode) {
    cfgStrategicMode.addEventListener('change', async () => {
      const ok = await pushConfig({ strategic_mode: Boolean(cfgStrategicMode.checked) }, '战略大脑模式');
      if (!ok) refreshStatusOnce();
    });
  }

  if (cfgDailyEnabled) {
    cfgDailyEnabled.addEventListener('change', async () => {
      await pushConfig({ daily_routine_enabled: Boolean(cfgDailyEnabled.checked) }, '每日定时日常开关');
      refreshStatusOnce();
    });
  }

  async function saveDailyTimes() {
    if (!cfgDailyTimes) return;
    await pushConfig({ daily_routine_times: cfgDailyTimes.value.trim() }, '每日定时时间');
    refreshStatusOnce();
  }

  if (saveDailyTimesBtn) {
    saveDailyTimesBtn.addEventListener('click', saveDailyTimes);
  }

  if (cfgDailyTimes) {
    cfgDailyTimes.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        saveDailyTimes();
      }
    });
  }

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach((b) => {
        const isAct = b === btn;
        b.classList.toggle('active', isAct);
        b.setAttribute('aria-selected', String(isAct));
      });
      tabEvents.hidden = activeTab !== 'events';
      tabDiary.hidden = activeTab !== 'diary';
      tabLessons.hidden = activeTab !== 'lessons';
      if (tabLedger) tabLedger.hidden = activeTab !== 'ledger';
      if (eventFilterGroup) eventFilterGroup.hidden = activeTab !== 'events';
      if (clearFeedBtn) clearFeedBtn.hidden = activeTab !== 'events';
      if (activeTab === 'diary') loadDiary();
      if (activeTab === 'lessons') loadLessons();
      if (activeTab === 'ledger') loadLedger();
    });
  });

  // ---------- Bootstrap ----------
  renderRecentDirectives();
  presentScreen();
  refreshStatusOnce();
  connectSSE();
  loadDiary();
  loadLessons();
})();
