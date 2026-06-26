/**
 * VisionTrack AI — Frontend Controller
 * =====================================================
 * Handles:
 * - Tab navigation
 * - Webcam streaming controls (start/stop/pause/resume)
 * - Image upload & detection
 * - Video upload & processing
 * - Live stats polling (every 800ms)
 * - Object counter + tracking ID display
 * - Confidence slider
 * - Snapshot & Recording
 * - Detection history
 * - Drag & drop uploads
 * - Keyboard shortcuts
 * - Theme toggle (dark/light)
 * - Voice toggle
 * - Toast notifications
 */

'use strict';

// ─── State ────────────────────────────────────────────────────────────────────
const App = {
  webcamActive:   false,
  paused:         false,
  recording:      false,
  lastImageFile:  null,        // Last uploaded image File object
  outputImageFile: null,       // Filename of processed image on server
  lastVideoFile:  null,
  outputVideoFile: null,
  pollInterval:   null,        // setInterval handle for stats polling
  theme:          'dark',      // 'dark' | 'light'
  voice:          false,       // Voice announcements
};


// ─── DOM Shortcuts ─────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);


// ═══════════════════════════════════════════════════════════════════════════════
// INIT — run when DOM is ready
// ═══════════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
  initNavTabs();
  initConfidenceSlider();
  initWebcamControls();
  initImageControls();
  initVideoControls();
  initHistoryControls();
  initThemeToggle();
  initVoiceToggle();
  initKeyboardShortcuts();
  initDragDrop();
  startStatsPoll();
});


// ═══════════════════════════════════════════════════════════════════════════════
// 1. TAB NAVIGATION
// ═══════════════════════════════════════════════════════════════════════════════
function initNavTabs() {
  const tabs   = document.querySelectorAll('.nav-tab');
  const panels = {
    webcam:  $('panel-webcam'),
    image:   $('panel-image'),
    video:   $('panel-video'),
    history: $('panel-history'),
  };

  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      // Deactivate all tabs
      tabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');

      // Hide all panels, show the selected one
      Object.values(panels).forEach(p => p.style.display = 'none');
      const key = tab.dataset.tab;
      if (panels[key]) panels[key].style.display = 'block';

      // When switching to history, refresh it
      if (key === 'history') loadHistory();
    });
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// 2. CONFIDENCE SLIDER
// ═══════════════════════════════════════════════════════════════════════════════
function initConfidenceSlider() {
  const slider = $('confSlider');

  slider.addEventListener('input', () => {
    const pct = parseInt(slider.value);
    $('infoConf').textContent = `${pct}%`;

    // Send to backend
    fetch('/set_confidence', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ confidence: pct / 100 }),
    }).catch(console.error);
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// 3. WEBCAM CONTROLS
// ═══════════════════════════════════════════════════════════════════════════════
function initWebcamControls() {
  $('btnStart').addEventListener('click',       startWebcam);
  $('btnStop').addEventListener('click',        stopWebcam);
  $('btnPause').addEventListener('click',       pauseWebcam);
  $('btnResume').addEventListener('click',      resumeWebcam);
  $('btnSnapshot').addEventListener('click',    takeSnapshot);
  $('btnRecord').addEventListener('click',      startRecording);
  $('btnStopRecord').addEventListener('click',  stopRecording);
}

function startWebcam() {
  fetch('/start_webcam', { method: 'POST' })
    .then(() => {
      App.webcamActive = true;

      // Show the video stream
      const feed = $('webcamFeed');
      feed.src = `/video_feed?t=${Date.now()}`;
      feed.style.display = 'block';
      $('videoPlaceholder').style.display = 'none';

      // Update button states
      $('btnStart').disabled    = true;
      $('btnStop').disabled     = false;
      $('btnPause').disabled    = false;
      $('btnSnapshot').disabled = false;
      $('btnRecord').disabled   = false;

      // Update status
      setStatus('Live', 'active');
      $('liveBadge').style.display = 'inline-flex';

      toast('Webcam started', 'success');
    })
    .catch(() => toast('Failed to start webcam', 'error'));
}

function stopWebcam() {
  fetch('/stop_webcam', { method: 'POST' })
    .then(() => {
      App.webcamActive = false;
      App.paused       = false;
      App.recording    = false;

      // Hide feed
      $('webcamFeed').style.display = 'none';
      $('webcamFeed').src = '';
      $('videoPlaceholder').style.display = 'flex';
      $('videoOverlay').style.display = 'none';

      // Reset buttons
      $('btnStart').disabled    = false;
      $('btnStop').disabled     = true;
      $('btnPause').disabled    = true;
      $('btnPause').style.display   = 'inline-flex';
      $('btnResume').style.display  = 'none';
      $('btnSnapshot').disabled = true;
      $('btnRecord').disabled   = true;
      $('btnRecord').style.display     = 'inline-flex';
      $('btnStopRecord').style.display = 'none';
      $('recordBadge').style.display   = 'none';

      setStatus('Idle', '');
      $('liveBadge').style.display = 'none';
      toast('Webcam stopped', 'info');
    })
    .catch(console.error);
}

function pauseWebcam() {
  fetch('/pause_webcam', { method: 'POST' })
    .then(() => {
      App.paused = true;
      $('videoOverlay').style.display = 'flex';
      $('btnPause').style.display  = 'none';
      $('btnResume').style.display = 'inline-flex';
      setStatus('Paused', 'paused');
      toast('Paused', 'info');
    });
}

function resumeWebcam() {
  fetch('/resume_webcam', { method: 'POST' })
    .then(() => {
      App.paused = false;
      $('videoOverlay').style.display = 'none';
      $('btnPause').style.display  = 'inline-flex';
      $('btnResume').style.display = 'none';
      setStatus('Live', 'active');
      toast('Resumed', 'success');
    });
}

function takeSnapshot() {
  fetch('/take_snapshot', { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.status === 'ok') {
        // Auto-download the snapshot
        const a = document.createElement('a');
        a.href = `/download_snapshot/${data.filename}`;
        a.download = data.filename;
        a.click();
        toast('Snapshot saved!', 'success');
      } else {
        toast(data.error || 'Snapshot failed', 'error');
      }
    });
}

function startRecording() {
  fetch('/start_recording', { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.status === 'ok') {
        App.recording = true;
        $('btnRecord').style.display     = 'none';
        $('btnStopRecord').style.display = 'inline-flex';
        $('recordBadge').style.display   = 'inline-flex';
        toast('Recording started', 'success');
      } else {
        toast(data.error || 'Could not start recording', 'error');
      }
    });
}

function stopRecording() {
  fetch('/stop_recording', { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      App.recording = false;
      $('btnRecord').style.display     = 'inline-flex';
      $('btnStopRecord').style.display = 'none';
      $('recordBadge').style.display   = 'none';

      if (data.status === 'ok' && data.filename) {
        toast('Recording saved — downloading…', 'success');
        const a = document.createElement('a');
        a.href = `/download_recording/${data.filename}`;
        a.download = data.filename;
        a.click();
      } else {
        toast(data.error || 'Recording stopped', 'info');
      }
    });
}


// ═══════════════════════════════════════════════════════════════════════════════
// 4. IMAGE DETECTION
// ═══════════════════════════════════════════════════════════════════════════════
function initImageControls() {
  const input = $('imageInput');

  // File picker
  input.addEventListener('change', e => {
    if (e.target.files[0]) handleImageFile(e.target.files[0]);
  });

  $('btnRunImage').addEventListener('click', runImageDetection);

  $('btnDownloadImage').addEventListener('click', () => {
    if (App.outputImageFile) {
      const a = document.createElement('a');
      a.href = `/download_image/${App.outputImageFile}`;
      a.download = App.outputImageFile;
      a.click();
    }
  });

  $('btnClearImage').addEventListener('click', () => {
    App.lastImageFile   = null;
    App.outputImageFile = null;
    input.value = '';
    $('imagePreviewWrap').style.display = 'none';
    $('imageControls').style.display    = 'none';
    $('imageResults').style.display     = 'none';
    $('imageDropZone').style.display    = 'block';
    $('btnDownloadImage').disabled      = true;
  });
}

function handleImageFile(file) {
  if (!file) return;
  App.lastImageFile = file;

  // Show original preview
  const reader = new FileReader();
  reader.onload = e => {
    $('imgOriginal').src = e.target.result;
    $('imgDetected').src = '';
  };
  reader.readAsDataURL(file);

  $('imageDropZone').style.display    = 'none';
  $('imagePreviewWrap').style.display = 'block';
  $('imageControls').style.display    = 'flex';
  $('imageResults').style.display     = 'none';
  $('btnDownloadImage').disabled      = true;
  App.outputImageFile = null;
}

function runImageDetection() {
  if (!App.lastImageFile) return;

  showLoading('Running detection…');

  const formData = new FormData();
  formData.append('image', App.lastImageFile);

  fetch('/detect_image', { method: 'POST', body: formData })
    .then(r => r.json())
    .then(data => {
      hideLoading();
      if (data.error) { toast(data.error, 'error'); return; }

      // Show annotated result
      $('imgDetected').src = `data:image/jpeg;base64,${data.image_b64}`;
      App.outputImageFile  = data.output_file;
      $('btnDownloadImage').disabled = false;

      // Show results summary
      const resultEl = $('imageResults');
      resultEl.style.display = 'block';
      resultEl.innerHTML = buildResultsHTML(data);

      toast(`Detected ${data.total} objects in ${data.inference_ms}ms`, 'success');
    })
    .catch(() => { hideLoading(); toast('Detection request failed', 'error'); });
}

function buildResultsHTML(data) {
  const counts = data.object_counts || {};
  const chips  = Object.entries(counts)
    .map(([name, cnt]) =>
      `<div class="result-chip">
         <span>${name}</span>
         <span class="chip-count">${cnt}</span>
       </div>`
    ).join('');

  return `
    <h4><i class="ph ph-magnifying-glass"></i> Detection Results</h4>
    <div style="font-size:12px;color:var(--text2);margin-bottom:8px;">
      ${data.total} objects found &nbsp;·&nbsp; ${data.inference_ms}ms inference
    </div>
    <div class="result-grid">${chips || '<span style="color:var(--text3)">No objects detected</span>'}</div>
  `;
}


// ═══════════════════════════════════════════════════════════════════════════════
// 5. VIDEO DETECTION
// ═══════════════════════════════════════════════════════════════════════════════
function initVideoControls() {
  const input = $('videoInput');

  input.addEventListener('change', e => {
    if (e.target.files[0]) handleVideoFile(e.target.files[0]);
  });

  $('btnRunVideo').addEventListener('click', runVideoDetection);

  $('btnDownloadVideo').addEventListener('click', () => {
    if (App.outputVideoFile) {
      const a = document.createElement('a');
      a.href = `/download_video/${App.outputVideoFile}`;
      a.download = App.outputVideoFile;
      a.click();
    }
  });

  $('btnClearVideo').addEventListener('click', () => {
    App.lastVideoFile   = null;
    App.outputVideoFile = null;
    input.value = '';
    $('videoDropZone').style.display    = 'block';
    $('videoPreviewWrap').style.display = 'none';
    $('videoControls').style.display    = 'none';
    $('videoResults').style.display     = 'none';
    $('videoProgress').style.display    = 'none';
    $('btnDownloadVideo').disabled      = true;
  });
}

function handleVideoFile(file) {
  App.lastVideoFile = file;
  const url = URL.createObjectURL(file);
  $('videoPreview').src = url;
  $('videoDropZone').style.display    = 'none';
  $('videoPreviewWrap').style.display = 'block';
  $('videoControls').style.display    = 'flex';
  $('videoResults').style.display     = 'none';
  $('btnDownloadVideo').disabled      = true;
  App.outputVideoFile = null;
}

function runVideoDetection() {
  if (!App.lastVideoFile) return;

  showLoading('Processing video frames…');

  // Animate a fake progress bar (real progress would need SSE)
  $('videoProgress').style.display = 'block';
  animateProgress();

  const formData = new FormData();
  formData.append('video', App.lastVideoFile);

  fetch('/detect_video', { method: 'POST', body: formData })
    .then(r => r.json())
    .then(data => {
      hideLoading();
      $('progressFill').style.width = '100%';

      if (data.error) { toast(data.error, 'error'); return; }

      App.outputVideoFile = data.output_file;
      $('btnDownloadVideo').disabled = false;

      const resultEl = $('videoResults');
      resultEl.style.display = 'block';
      const counts = data.object_counts || {};
      const chips  = Object.entries(counts)
        .map(([name, cnt]) =>
          `<div class="result-chip"><span>${name}</span><span class="chip-count">${cnt}</span></div>`
        ).join('');

      resultEl.innerHTML = `
        <h4><i class="ph ph-film-strip"></i> Video Processing Complete</h4>
        <div style="font-size:12px;color:var(--text2);margin-bottom:8px;">
          ${data.frame_count} frames · ${data.total_objects} total detections · ${data.avg_inf_ms}ms avg inference
        </div>
        <div class="result-grid">${chips || '<span style="color:var(--text3)">No objects detected</span>'}</div>
      `;

      toast(`Video processed! ${data.total_objects} objects found.`, 'success');
    })
    .catch(() => { hideLoading(); toast('Video processing failed', 'error'); });
}

function animateProgress() {
  let pct = 0;
  const fill = $('progressFill');
  const pctLabel = $('progressPct');
  const interval = setInterval(() => {
    pct = Math.min(pct + Math.random() * 3, 90);
    fill.style.width = pct + '%';
    pctLabel.textContent = Math.round(pct) + '%';
    if (pct >= 90) clearInterval(interval);
  }, 400);
}


// ═══════════════════════════════════════════════════════════════════════════════
// 6. LIVE STATS POLLING
// ═══════════════════════════════════════════════════════════════════════════════
function startStatsPoll() {
  // Poll every 800ms while the page is open
  App.pollInterval = setInterval(fetchStats, 800);
}

function fetchStats() {
  fetch('/get_stats')
    .then(r => r.json())
    .then(data => {
      // Update stat cards
      $('statFps').textContent    = data.fps.toFixed(1);
      $('statInf').textContent    = data.inference_ms + 'ms';
      $('statObjs').textContent   = data.total_detections;
      $('statFrames').textContent = formatNumber(data.frame_count);

      // Info row
      $('infoModel').textContent  = data.model_name;
      $('infoSource').textContent = data.current_source;
      $('infoConf').textContent   = data.confidence + '%';

      // Slider sync
      $('confSlider').value = data.confidence;

      // Object counters
      renderObjectCounters(data.object_counts);

      // Tracking IDs
      renderTrackingIds(data.tracking_ids);

      // Status dot
      if (data.webcam_active && !data.paused) {
        setStatus('Live', 'active');
      } else if (data.paused) {
        setStatus('Paused', 'paused');
      }
    })
    .catch(() => {/* Server might be starting */});
}

function renderObjectCounters(counts) {
  const container = $('objectCounters');
  const entries   = Object.entries(counts);

  if (entries.length === 0) {
    container.innerHTML = '<div class="counter-empty">No detections yet</div>';
    return;
  }

  const max = Math.max(...entries.map(([, v]) => v));

  container.innerHTML = entries
    .sort((a, b) => b[1] - a[1])   // Sort by count descending
    .map(([name, cnt]) => {
      const pct = Math.round((cnt / max) * 100);
      return `
        <div class="counter-row">
          <span class="counter-name">${name}</span>
          <div class="counter-bar-wrap">
            <div class="counter-bar" style="width:${pct}%"></div>
          </div>
          <span class="counter-num">${cnt}</span>
        </div>
      `;
    }).join('');
}

function renderTrackingIds(ids) {
  const container = $('trackingIds');

  if (!ids || ids.length === 0) {
    container.innerHTML = '<span class="tracking-empty">–</span>';
    return;
  }

  container.innerHTML = ids
    .slice(0, 20)   // Show max 20 IDs to avoid overflow
    .map(id => `<span class="tracking-chip">ID:${id}</span>`)
    .join('');
}


// ═══════════════════════════════════════════════════════════════════════════════
// 7. DETECTION HISTORY
// ═══════════════════════════════════════════════════════════════════════════════
function initHistoryControls() {
  $('historySearch').addEventListener('input', debounce(() => {
    loadHistory($('historySearch').value);
  }, 400));

  $('btnClearHistory').addEventListener('click', () => {
    fetch('/clear_history', { method: 'POST' })
      .then(() => {
        loadHistory();
        toast('History cleared', 'info');
      });
  });
}

function loadHistory(query = '') {
  const url = query ? `/get_history?q=${encodeURIComponent(query)}` : '/get_history';
  fetch(url)
    .then(r => r.json())
    .then(data => renderHistory(data.history));
}

function renderHistory(history) {
  const container = $('historyList');

  if (!history || history.length === 0) {
    container.innerHTML = `
      <div class="empty-state">
        <i class="ph ph-database"></i>
        <p>No detection sessions yet.</p>
        <p>Run detection on an image or video to see history here.</p>
      </div>`;
    return;
  }

  container.innerHTML = history.map(h => {
    const objChips = Object.entries(h.objects_found)
      .slice(0, 6)
      .map(([name, cnt]) => `<span class="history-obj-chip">${name} (${cnt})</span>`)
      .join('');

    return `
      <div class="history-card">
        <div class="history-card-header">
          <span class="history-source">${escapeHTML(h.source)}</span>
          <span class="history-type">${h.source_type}</span>
        </div>
        <div class="history-meta">
          ${h.date} &nbsp;·&nbsp; ${h.total_objects} objects &nbsp;·&nbsp; ${h.processing_time}ms
        </div>
        <div class="history-objects">${objChips || '<span style="color:var(--text3)">No objects</span>'}</div>
      </div>
    `;
  }).join('');
}


// ═══════════════════════════════════════════════════════════════════════════════
// 8. THEME TOGGLE
// ═══════════════════════════════════════════════════════════════════════════════
function initThemeToggle() {
  const btn = $('themeToggle');
  const icon = btn.querySelector('i');

  btn.addEventListener('click', () => {
    App.theme = App.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', App.theme);
    icon.className = App.theme === 'dark' ? 'ph ph-moon' : 'ph ph-sun';
    localStorage.setItem('vt-theme', App.theme);
  });

  // Restore saved theme
  const saved = localStorage.getItem('vt-theme');
  if (saved) {
    App.theme = saved;
    document.documentElement.setAttribute('data-theme', saved);
    icon.className = saved === 'dark' ? 'ph ph-moon' : 'ph ph-sun';
  }
}


// ═══════════════════════════════════════════════════════════════════════════════
// 9. VOICE TOGGLE
// ═══════════════════════════════════════════════════════════════════════════════
function initVoiceToggle() {
  const btn  = $('voiceToggle');
  const icon = btn.querySelector('i');

  btn.addEventListener('click', () => {
    App.voice = !App.voice;
    icon.className = App.voice ? 'ph ph-speaker-simple-high' : 'ph ph-speaker-simple-x';
    btn.style.color = App.voice ? 'var(--accent)' : '';

    fetch('/set_voice', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ enabled: App.voice }),
    });

    toast(`Voice ${App.voice ? 'enabled' : 'disabled'}`, 'info');
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// 10. KEYBOARD SHORTCUTS
// ═══════════════════════════════════════════════════════════════════════════════
function initKeyboardShortcuts() {
  document.addEventListener('keydown', e => {
    // Ignore shortcuts when typing in input fields
    if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;

    switch (e.code) {
      case 'Space':
        e.preventDefault();
        if (App.webcamActive) {
          App.paused ? resumeWebcam() : pauseWebcam();
        }
        break;

      case 'KeyS':
        if (App.webcamActive) takeSnapshot();
        break;

      case 'KeyR':
        if (App.webcamActive && !App.recording) startRecording();
        break;

      case 'Escape':
        if (App.webcamActive) stopWebcam();
        break;
    }
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// 11. DRAG & DROP UPLOADS
// ═══════════════════════════════════════════════════════════════════════════════
function initDragDrop() {
  setupDrop('imageDropZone', 'imageInput', handleImageFile);
  setupDrop('videoDropZone', 'videoInput', handleVideoFile);
}

function setupDrop(zoneId, inputId, handler) {
  const zone = $(zoneId);
  if (!zone) return;

  zone.addEventListener('click', () => $(inputId).click());

  zone.addEventListener('dragover', e => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });

  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));

  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handler(file);
  });
}


// ═══════════════════════════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════════════════════════

/** Display status dot + text in the navbar */
function setStatus(text, state) {
  const dot  = $('statusDot');
  const label = $('statusText');
  label.textContent = text;
  dot.className = 'status-dot' + (state ? ` ${state}` : '');
}

/** Show a toast notification */
function toast(message, type = 'info') {
  const icons = { success: 'ph-check-circle', error: 'ph-x-circle', info: 'ph-info' };
  const container = $('toastContainer');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `<i class="ph ${icons[type] || 'ph-info'} toast-icon"></i><span>${escapeHTML(message)}</span>`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

/** Show full-screen loading overlay */
function showLoading(message = 'Processing…') {
  $('loadingText').textContent = message;
  $('loadingOverlay').style.display = 'flex';
}

/** Hide loading overlay */
function hideLoading() {
  $('loadingOverlay').style.display = 'none';
}

/** Format large numbers with K/M abbreviations */
function formatNumber(n) {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
  if (n >= 1_000)     return (n / 1_000).toFixed(1) + 'K';
  return String(n);
}

/** Escape HTML to prevent XSS */
function escapeHTML(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** Debounce: delay function execution until after `delay`ms of inactivity */
function debounce(fn, delay) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}
