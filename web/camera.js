/* Camera -> OCR -> spoken explanation.  Include with ONE tag (after the main script):
 *     <script src="/static/camera.js" defer></script>
 * Adds a floating camera button. Flow: open rear camera (getUserMedia, facingMode environment;
 * falls back to the phone's photo picker) -> capture -> ask by voice (tap mic) or type ->
 * POST /api/vision -> answer chunks spoken in order through /api/tts.
 * Events for the host page: window 'camera-ocr:open' / 'camera-ocr:close' (e.g. pause hands-free VAD
 * while the camera panel is open) and 'camera-ocr:answer' (detail = /api/vision response).
 * If the host page has a global `history` array (index.html does), it is sent and extended.
 */
(() => {
  if (window.CameraOCR) return;
  const LANGS = [['hi-IN', 'हिंदी'], ['en-IN', 'English'], ['bn-IN', 'বাংলা'], ['ta-IN', 'தமிழ்'],
    ['te-IN', 'తెలుగు'], ['mr-IN', 'मराठी'], ['gu-IN', 'ગુજરાતી'], ['kn-IN', 'ಕನ್ನಡ'],
    ['ml-IN', 'മലയാളം'], ['pa-IN', 'ਪੰਜਾਬੀ'], ['od-IN', 'ଓଡ଼ିଆ']];
  const T = {  // tiny UI strings (hi / en)
    hi: { ask: 'पूछें', retake: 'फिर से', snap: 'फोटो लें', gallery: 'गैलरी', ph: 'सवाल लिखें (या माइक दबाएँ)…',
          rec: 'बोलिए… रोकने के लिए फिर दबाएँ', read: 'पढ़ रहा हूँ…', think: 'समझ रहा हूँ…', ocr: 'फोटो में पढ़ा गया टेक्स्ट',
          nocam: 'कैमरा नहीं खुला — गैलरी से फोटो चुनें', err: 'कुछ गड़बड़ हुई', need: 'पहले फोटो लें' },
    en: { ask: 'Ask', retake: 'Retake', snap: 'Take photo', gallery: 'Gallery', ph: 'Type a question (or tap mic)…',
          rec: 'Listening… tap again to stop', read: 'Reading the photo…', think: 'Thinking…', ocr: 'Text read from the photo',
          nocam: 'Camera unavailable — pick a photo instead', err: 'Something went wrong', need: 'Take a photo first' },
  };
  const MAX_SIDE = 1920, TTS_TIMEOUT_MS = 20000, VISION_TIMEOUT_MS = 60000;

  const css = `
  .cocr-fab{position:fixed;right:16px;bottom:calc(16px + env(safe-area-inset-bottom));z-index:9998;width:60px;height:60px;
    border-radius:50%;border:0;background:#0b6e4f;color:#fff;box-shadow:0 4px 14px rgba(0,0,0,.3);display:flex;
    align-items:center;justify-content:center;cursor:pointer}
  .cocr-fab svg,.cocr-btn svg{width:28px;height:28px}
  .cocr-panel{position:fixed;inset:0;z-index:9999;background:#111;color:#f4f4f4;display:none;flex-direction:column;
    font:16px/1.4 system-ui,-apple-system,"Noto Sans",sans-serif}
  .cocr-panel.open{display:flex}
  .cocr-top{display:flex;align-items:center;gap:8px;padding:10px 16px;padding-top:calc(10px + env(safe-area-inset-top))}
  .cocr-top select{flex:0 0 auto;font-size:15px;padding:6px;border-radius:8px;background:#222;color:#eee;border:1px solid #444}
  .cocr-top .sp{flex:1}
  .cocr-x{background:none;border:0;color:#fff;font-size:30px;line-height:1;padding:4px 8px;cursor:pointer}
  .cocr-view{position:relative;flex:1 1 auto;min-height:0;display:flex;align-items:center;justify-content:center;background:#000;overflow:hidden}
  .cocr-view video,.cocr-view img{max-width:100%;max-height:100%;object-fit:contain}
  .cocr-msg{position:absolute;left:16px;right:16px;bottom:12px;text-align:center;font-size:15px;color:#ddd;text-shadow:0 1px 3px #000}
  .cocr-bottom{padding:10px 16px calc(12px + env(safe-area-inset-bottom));background:#181818;max-height:55vh;overflow-y:auto}
  .cocr-row{display:flex;gap:8px;align-items:center;margin-bottom:8px}
  .cocr-btn{border:0;border-radius:12px;padding:12px 14px;font-size:16px;background:#2a2a2a;color:#fff;cursor:pointer;
    display:flex;align-items:center;justify-content:center;gap:6px;min-height:48px}
  .cocr-btn.primary{background:#0b6e4f;flex:1}
  .cocr-btn.rec{background:#b3261e}
  .cocr-btn:disabled{opacity:.5}
  .cocr-q{flex:1;min-width:0;font-size:16px;padding:12px;border-radius:12px;border:1px solid #444;background:#222;color:#fff}
  .cocr-ans{font-size:18px;margin:6px 0;white-space:pre-wrap}
  .cocr-meta{font-size:12px;color:#999}
  .cocr-panel details{margin-top:6px;font-size:14px;color:#ccc}
  .cocr-panel details pre{white-space:pre-wrap;font:14px/1.4 inherit;margin:6px 0 0}
  .cocr-hide{display:none!important}`;

  const ICON_CAM = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M9 3 7.2 5H4a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-3.2L15 3H9zm3 5a5 5 0 1 1 0 10 5 5 0 0 1 0-10zm0 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6z"/></svg>';
  const ICON_MIC = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.9V21h2v-3.1A7 7 0 0 0 19 11h-2z"/></svg>';

  const el = (tag, attrs = {}, html = '') => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };

  const style = el('style'); style.textContent = css; document.head.appendChild(style);
  const fab = el('button', { className: 'cocr-fab', title: 'Camera', ariaLabel: 'Camera: read and explain text' }, ICON_CAM);
  const panel = el('div', { className: 'cocr-panel' });
  panel.innerHTML = `
    <div class="cocr-top"><select class="cocr-lang"></select><span class="sp"></span><button class="cocr-x" aria-label="Close">×</button></div>
    <div class="cocr-view"><video playsinline muted autoplay></video><img class="cocr-hide" alt=""><div class="cocr-msg"></div></div>
    <div class="cocr-bottom">
      <div class="cocr-row cocr-snaprow"><button class="cocr-btn cocr-gal"></button><button class="cocr-btn primary cocr-snap"></button></div>
      <div class="cocr-row cocr-askrow cocr-hide"><button class="cocr-btn cocr-retake"></button>
        <input class="cocr-q" type="text" enterkeyhint="send"><button class="cocr-btn cocr-mic" aria-label="Speak question">${ICON_MIC}</button>
        <button class="cocr-btn primary cocr-ask" style="flex:0 0 auto"></button></div>
      <div class="cocr-out cocr-hide"><div class="cocr-ans"></div><div class="cocr-meta"></div>
        <details><summary class="cocr-ocrsum"></summary><pre class="cocr-ocr"></pre></details></div>
      <input class="cocr-file cocr-hide" type="file" accept="image/*" capture="environment">
    </div>`;
  document.body.append(fab, panel);
  const $ = s => panel.querySelector(s);
  const video = $('video'), img = $('img'), msg = $('.cocr-msg'), langSel = $('.cocr-lang'), q = $('.cocr-q');
  const micBtn = $('.cocr-mic'), askBtn = $('.cocr-ask'), out = $('.cocr-out'), file = $('.cocr-file');

  const pageLang = (document.documentElement.lang || 'hi').toLowerCase().split('-')[0];
  let saved = null; try { saved = localStorage.getItem('cocr-lang'); } catch (e) {}
  LANGS.forEach(([v, n]) => langSel.append(el('option', { value: v, textContent: n })));
  langSel.value = saved || (LANGS.find(([v]) => v.startsWith(pageLang + '-')) || LANGS[0])[0];
  const t = k => (T[langSel.value.startsWith('hi') ? 'hi' : 'en'])[k];
  function relabel() {
    $('.cocr-snap').textContent = t('snap'); $('.cocr-gal').textContent = t('gallery');
    $('.cocr-retake').textContent = t('retake'); askBtn.textContent = t('ask'); q.placeholder = t('ph');
    $('.cocr-ocrsum').textContent = t('ocr');
  }
  langSel.onchange = () => { try { localStorage.setItem('cocr-lang', langSel.value); } catch (e) {} relabel(); };
  relabel();

  let stream = null, photo = null, rec = null, recChunks = [], busy = null, playing = null;

  async function startCamera() {
    msg.textContent = '';
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { msg.textContent = t('nocam'); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
      video.srcObject = stream; video.classList.remove('cocr-hide'); await video.play().catch(() => {});
    } catch (e) { msg.textContent = t('nocam'); }
  }
  function stopCamera() { if (stream) stream.getTracks().forEach(tr => tr.stop()); stream = null; video.srcObject = null; }

  function showPhoto(blob) {
    photo = blob; stopCamera();
    img.src = URL.createObjectURL(blob); img.classList.remove('cocr-hide'); video.classList.add('cocr-hide');
    $('.cocr-snaprow').classList.add('cocr-hide'); $('.cocr-askrow').classList.remove('cocr-hide');
    msg.textContent = '';
  }
  function resetToCamera() {
    stopAll(); photo = null; img.classList.add('cocr-hide'); out.classList.add('cocr-hide');
    $('.cocr-snaprow').classList.remove('cocr-hide'); $('.cocr-askrow').classList.add('cocr-hide');
    startCamera();
  }

  function snap() {
    if (!stream || !video.videoWidth) { file.click(); return; }
    const s = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
    const c = el('canvas', { width: Math.round(video.videoWidth * s), height: Math.round(video.videoHeight * s) });
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    c.toBlob(b => b && showPhoto(b), 'image/jpeg', 0.9);
  }

  // ---- spoken question (tap to start / tap to stop) ----
  async function toggleMic() {
    if (rec && rec.state === 'recording') { rec.stop(); return; }
    let s;
    try { s = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } }); }
    catch (e) { msg.textContent = 'Mic: ' + e.message; return; }
    stopSpeech();
    const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find(m => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || '';
    rec = new MediaRecorder(s, mime ? { mimeType: mime } : undefined); recChunks = [];
    rec.ondataavailable = e => e.data.size && recChunks.push(e.data);
    rec.onstop = () => {
      s.getTracks().forEach(tr => tr.stop()); micBtn.classList.remove('rec'); msg.textContent = '';
      const type = rec.mimeType || 'audio/webm';
      const ext = type.includes('mp4') ? 'mp4' : type.includes('ogg') ? 'ogg' : 'webm';
      ask(new Blob(recChunks, { type }), 'question.' + ext);
    };
    rec.start(); micBtn.classList.add('rec'); msg.textContent = t('rec');
    setTimeout(() => rec && rec.state === 'recording' && rec.stop(), 15000);  // hard cap
  }

  // ---- ask + speak ----
  function hostHistory() { try { return (typeof history !== 'undefined' && Array.isArray(history)) ? history : null; } catch (e) { return null; } }

  async function ask(audioBlob, audioName) {
    if (!photo) { msg.textContent = t('need'); return; }
    stopAll();
    const ctrl = busy = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), VISION_TIMEOUT_MS);
    const fd = new FormData();
    fd.append('image', photo, 'photo.jpg');
    if (audioBlob) fd.append('audio', audioBlob, audioName); else fd.append('question', q.value.trim());
    fd.append('lang', langSel.value);
    const h = hostHistory(); fd.append('history', JSON.stringify(h ? h.slice(-6) : []));
    try { if (typeof SHOP_ID !== 'undefined') fd.append('shop', SHOP_ID); } catch (e) {}  // same khata as the voice page
    askBtn.disabled = micBtn.disabled = true; msg.textContent = t('read');
    out.classList.add('cocr-hide');
    try {
      const r = await fetch('/api/vision', { method: 'POST', body: fd, signal: ctrl.signal });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || r.status);
      msg.textContent = '';
      $('.cocr-ans').textContent = j.answer_text;
      const tm = j.timings || {};
      $('.cocr-meta').textContent = `${j.question ? '“' + j.question + '” · ' : ''}${j.lang} · OCR ${tm.ocr}s · LLM ${tm.llm}s${tm.stt ? ' · STT ' + tm.stt + 's' : ''}`;
      $('.cocr-ocr').textContent = j.ocr_text || '—';
      out.classList.remove('cocr-hide');
      if (h) h.push({ role: 'user', content: `[photo] ${j.question || ''}`.trim() }, { role: 'assistant', content: j.answer_text });
      window.dispatchEvent(new CustomEvent('camera-ocr:answer', { detail: j }));
      if (j.khata && window.refreshKhata) window.refreshKhata();  // MRP was added to a customer's khata
      speak(j.chunks || [j.answer_text], j.lang);
    } catch (e) {
      if (e.name !== 'AbortError' || busy === ctrl) msg.textContent = `${t('err')}: ${e.message}`;
    } finally { clearTimeout(timer); askBtn.disabled = micBtn.disabled = false; if (busy === ctrl) busy = null; }
  }

  function fetchTTS(text, lang, signal) {
    const c = new AbortController(), tm = setTimeout(() => c.abort(), TTS_TIMEOUT_MS);
    signal.addEventListener('abort', () => c.abort());
    return fetch('/api/tts', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, lang }), signal: c.signal })
      .then(r => r.json()).catch(() => ({ audio_b64: null })).finally(() => clearTimeout(tm));
  }
  function phoneVoice(lang) {
    if (!('speechSynthesis' in window)) return null;
    const vs = speechSynthesis.getVoices(), want = lang.toLowerCase(), base = want.split('-')[0];
    return vs.find(v => v.lang.toLowerCase().replace('_', '-') === want) || vs.find(v => v.lang.toLowerCase().startsWith(base)) || null;
  }
  async function speak(chunks, lang) {
    const ctrl = playing = new AbortController();
    const jobs = chunks.map(c => fetchTTS(c, lang, ctrl.signal));  // synthesize all at once, play in order
    for (let i = 0; i < chunks.length; i++) {
      const a = await jobs[i];
      if (ctrl.signal.aborted) return;
      await new Promise(res => {
        if (a && a.audio_b64) {
          const au = new Audio(`data:${a.mime};base64,${a.audio_b64}`);
          ctrl.signal.addEventListener('abort', () => { au.pause(); res(); });
          au.onended = au.onerror = res; au.play().catch(res);
        } else {
          const v = phoneVoice(lang);   // only with a matching phone voice (else it mangles the script)
          if (!v) return res();
          const u = new SpeechSynthesisUtterance(chunks[i]); u.voice = v; u.lang = v.lang;
          u.onend = u.onerror = res; speechSynthesis.speak(u);
        }
      });
    }
  }
  function stopSpeech() { if (playing) playing.abort(); playing = null; if ('speechSynthesis' in window) speechSynthesis.cancel(); }
  function stopAll() { stopSpeech(); if (busy) { const b = busy; busy = null; b.abort(); } }

  function open() { panel.classList.add('open'); window.dispatchEvent(new Event('camera-ocr:open')); resetToCamera(); }
  function close() {
    stopAll(); stopCamera(); if (rec && rec.state === 'recording') { rec.onstop = null; rec.stop(); }
    panel.classList.remove('open'); window.dispatchEvent(new Event('camera-ocr:close'));
  }

  fab.onclick = open;
  $('.cocr-x').onclick = close;
  $('.cocr-snap').onclick = snap;
  $('.cocr-gal').onclick = () => file.click();
  $('.cocr-retake').onclick = resetToCamera;
  micBtn.onclick = toggleMic;
  askBtn.onclick = () => ask();
  q.addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });
  file.onchange = () => { const f = file.files && file.files[0]; if (f) showPhoto(f); file.value = ''; };

  window.CameraOCR = { open, close };
})();
