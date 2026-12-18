/* Browser equivalent of DashboardEngine. The dashboard's rendering and controls are shared. */
const HANDS_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/';
const STARTERS = {I:['NEED','WANT','AM'], NEED:['WATER','HELP','FOOD'], PLEASE:['HELP','REPEAT','WAIT'], THANK:['YOU'], AM:['HUNGRY','THIRSTY','READY'], WANT:['TO','WATER','FOOD']};
const PRIORITY = 'HELP HELLO WATER PLEASE HOME FOOD THANKS YES NO SORRY STOP WAIT NEED TOILET MEDICINE DOCTOR HOSPITAL EMERGENCY'.split(' ');
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];

function handFeatures(landmarks, handedness) {
  const features = new Float64Array(126);
  landmarks.forEach((hand, index) => {
    const wrist = hand[0];
    const middle = hand[9];
    const scale = Math.hypot(middle.x - wrist.x, middle.y - wrist.y) || 1;
    const divisor = scale > 1e-6 ? scale : 1;
    const offset = handedness[index]?.label === 'Left' ? 0 : 63;
    hand.forEach((point, i) => {
      features[offset + i * 3] = (point.x - wrist.x) / divisor;
      features[offset + i * 3 + 1] = (point.y - wrist.y) / divisor;
      features[offset + i * 3 + 2] = point.z / divisor;
    });
  });
  return features;
}

function classify(model, classes, features) {
  const neighbors = [];
  for (let i = 0; i < model.length; i += 127) {
    let distance = 0;
    for (let j = 0; j < 126; j++) {
      const delta = model[i + j + 1] - features[j];
      distance += delta * delta;
    }
    if (neighbors.length === 5 && distance >= neighbors[4].distance) continue;
    neighbors.push({ distance, label: model[i] });
    neighbors.sort((a, b) => a.distance - b.distance);
    if (neighbors.length > 5) neighbors.pop();
  }
  const mean = neighbors.reduce((sum, n) => sum + Math.sqrt(n.distance), 0) / neighbors.length;
  const votes = classes.map((_, i) => neighbors.filter(n => n.label === i).length / neighbors.length);
  const ranks = classes.map((_, i) => i).sort((a, b) => votes[b] - votes[a]);
  const [first, second] = ranks;
  const confidence = votes[first];
  const pair = mean <= 2.2 && votes[second] >= 0.25 && confidence - votes[second] <= 0.25
    ? [classes[first], classes[second]].sort() : [];
  return { letter: confidence >= 0.6 && mean <= 2.2 ? classes[first] : null, confidence, pair };
}

function brailleSequence(text) {
  const cells = [];
  let numeric = false;
  [...text].forEach((letter, index) => {
    const digit = /^[0-9]$/.test(letter);
    if (digit && !numeric) cells.push({ letter:'#', index:index - 1 });
    if (numeric && /^[A-J]$/.test(letter)) cells.push({ letter:';', index:index - 1 });
    cells.push({ letter, index });
    numeric = digit;
  });
  return cells;
}

class BrowserEngine {
  constructor(braille) {
    this.braille = {...braille, '#':[3,4,5,6], ';':[5,6]};
    this.s = {candidate:null, confidence:0, hand_count:0, fps:0, camera_status:'Camera off', word:'', last_sent:'', alternatives:[], reader_supported:true, reader_wait:false, rendering_word:'', rendering_idx:-1, hw_connected:false, hw_port:'USB', hw_status:'Simulator', live_enabled:true, live_supported:false, active_letter:null, active_dots:[], cell_mode:'PREVIEW', auto_add:false, auto_progress:0, logs:[], classes:[], speech_id:0};
    this.events = [];
    this.vocabulary = PRIORITY;
    this.saved = {word:[], phrase:[], pairs:{}};
    try {
      const stored = JSON.parse(localStorage.getItem('v2b-phrasebook') || 'null');
      if (stored && Array.isArray(stored.word) && Array.isArray(stored.phrase) && stored.pairs) this.saved = stored;
    } catch {}
    this.beforeChoice = null;
    this.pending = null;
    this.pendingSince = 0;
    this.frames = 0;
    this.pairKey = '';
    this.pairSince = 0;
    this.seen = 0;
    this.noHandsSince = null;
    this.holdSince = null;
    this.lastAuto = null;
    this.playback = null;
    this.stream = null;
    this.cameraEpoch = 0;
    this.lastFrame = 0;
    this.lastLive = null;
    this.lastLiveAt = 0;
    this.port = null;
    this.writer = null;
    this.reader = null;
    this.writeChain = Promise.resolve();
  }

  log(tag, msg) {
    this.s.logs.push({time:new Date().toLocaleTimeString(), tag, msg});
    this.s.logs = this.s.logs.slice(-60);
  }
  speak(kind, text = '') {
    this.events.push({id:++this.s.speech_id, kind, text});
    this.events = this.events.slice(-128);
  }
  persist() {
    try { localStorage.setItem('v2b-phrasebook', JSON.stringify(this.saved)); } catch {}
  }
  async initialize() {
    this.canvas = document.getElementById('camera-canvas');
    this.video = document.getElementById('camera-video');
    this.cameraButton = document.getElementById('btn-camera');
    this.cameraButton.onclick = () => this.stream ? this.stopCamera() : this.startCamera();
    if (!navigator.serial) {
      document.getElementById('btn-connect').disabled = true;
      this.s.hw_status = 'Simulator · USB requires supported desktop browser';
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        this.stopCamera();
        if (this.port) this.stopOutput();
      }
    });
    window.addEventListener('pagehide', () => { this.stopCamera(); if (this.port) this.stopOutput(); });
    setInterval(() => this.tick(), 50);
    this.modelReady = Promise.all([fetch('./model.json'), fetch('./model.bin')]).then(async ([meta, data]) => {
      if (!meta.ok || !data.ok) throw new Error('Model files could not be loaded');
      const {classes, samples} = await meta.json();
      const buffer = await data.arrayBuffer();
      if (samples < 5 || buffer.byteLength !== samples * 127 * 8) throw new Error('Invalid model size');
      this.model = new Float64Array(buffer);
      this.s.classes = classes;
      this.log('SYS', `Loaded ${samples} gesture samples across ${classes.length} letters.`);
    }).catch(error => { this.modelError = error; this.log('SYS', error.message); });
    try {
      const response = await fetch('./completion_words.txt');
      if (!response.ok) throw new Error('Dictionary unavailable');
      const words = (await response.text()).split(/\r?\n/).map(w => w.trim().toUpperCase()).filter(w => /^[A-Z]+$/.test(w));
      this.vocabulary = [...new Set([...PRIORITY, ...words])];
    } catch (error) { this.log('SYS', error.message); }
  }

  async startCamera() {
    const epoch = ++this.cameraEpoch;
    this.cameraButton.disabled = true;
    this.s.camera_status = 'Loading hand tracking…';
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera requires HTTPS or localhost');
      await this.modelReady;
      if (this.modelError) throw this.modelError;
      if (!window.Hands) await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = HANDS_CDN + 'hands.js';
        script.crossOrigin = 'anonymous';
        script.onload = resolve;
        script.onerror = () => { script.remove(); reject(new Error('Could not load MediaPipe. Check your internet connection.')); };
        document.head.append(script);
      });
      if (epoch !== this.cameraEpoch) return;
      const stream = await navigator.mediaDevices.getUserMedia({audio:false, video:{width:{ideal:640}, height:{ideal:480}, facingMode:'user'}});
      if (epoch !== this.cameraEpoch) { stream.getTracks().forEach(track => track.stop()); return; }
      this.stream = stream;
      this.video.srcObject = stream;
      stream.getVideoTracks()[0].addEventListener('ended', () => this.stopCamera());
      await this.video.play();
      this.inputCanvas = document.createElement('canvas');
      this.inputCanvas.width = this.canvas.width = Math.min(640, this.video.videoWidth);
      this.inputCanvas.height = this.canvas.height = Math.round(this.video.videoHeight * this.canvas.width / this.video.videoWidth);
      const hands = new window.Hands({locateFile:file => HANDS_CDN + file});
      this.hands = hands;
      hands.setOptions({maxNumHands:2, modelComplexity:0, minDetectionConfidence:0.7, minTrackingConfidence:0.5});
      hands.onResults(results => { if (epoch === this.cameraEpoch) this.onResults(results); });
      this.cameraButton.textContent = 'Stop camera';
      this.cameraButton.disabled = false;
      let lastVideoTime = -1;
      const loop = async () => {
        if (epoch !== this.cameraEpoch || !this.stream) { await hands.close().catch(() => {}); return; }
        try {
          if (this.video.readyState >= 2 && this.video.currentTime !== lastVideoTime) {
            lastVideoTime = this.video.currentTime;
            const context = this.inputCanvas.getContext('2d');
            context.setTransform(-1, 0, 0, 1, this.inputCanvas.width, 0);
            context.drawImage(this.video, 0, 0, this.inputCanvas.width, this.inputCanvas.height);
            await hands.send({image:this.inputCanvas});
          }
          if (epoch === this.cameraEpoch) requestAnimationFrame(loop);
          else await hands.close();
        } catch (error) {
          if (epoch === this.cameraEpoch) { this.stopCamera(); this.s.camera_status = `Tracking error: ${error.message}`; }
          await hands.close().catch(() => {});
        }
      };
      requestAnimationFrame(loop);
    } catch (error) {
      if (epoch === this.cameraEpoch) { this.stopCamera(); this.s.camera_status = error.message || 'Camera permission denied'; this.log('CAM', this.s.camera_status); }
    } finally { this.cameraButton.disabled = false; }
  }

  stopCamera() {
    ++this.cameraEpoch;
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
    if (this.canvas) this.canvas.getContext('2d').clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.cameraButton) { this.cameraButton.textContent = 'Start camera'; this.cameraButton.disabled = false; }
    this.s.camera_status = 'Camera off';
    this.s.fps = 0;
    this.resetSign();
  }

  resetSign() {
    Object.assign(this.s, {candidate:null, confidence:0, hand_count:0, auto_progress:0, alternatives:[]});
    this.pending = null;
    this.frames = 0;
    this.pairKey = '';
    this.holdSince = null;
    this.lastAuto = null;
    this.lastFrame = 0;
  }

  onResults(results) {
    const now = performance.now();
    const context = this.canvas.getContext('2d');
    const {width, height} = this.canvas;
    context.drawImage(results.image, 0, 0, width, height);
    const landmarks = results.multiHandLandmarks || [];
    for (const hand of landmarks) {
      context.strokeStyle = '#b4e144'; context.lineWidth = 2;
      for (const [a,b] of HAND_EDGES) {
        context.beginPath(); context.moveTo(hand[a].x * width, hand[a].y * height); context.lineTo(hand[b].x * width, hand[b].y * height); context.stroke();
      }
      context.fillStyle = '#f2f9f2';
      for (const p of hand) { context.beginPath(); context.arc(p.x * width, p.y * height, 2, 0, Math.PI * 2); context.fill(); }
    }
    if (this.lastFrame) this.s.fps = this.s.fps ? 0.8 * this.s.fps + 0.2 * 1000 / (now - this.lastFrame) : 1000 / (now - this.lastFrame);
    this.lastFrame = now;
    this.s.camera_status = 'Camera active';
    const prediction = landmarks.length ? classify(this.model, this.s.classes, handFeatures(landmarks, results.multiHandedness || [])) : {letter:null,confidence:0,pair:[]};
    this.updateSign(prediction, landmarks.length, now);
  }

  updateSign({letter, confidence, pair}, count, now) {
    const s = this.s;
    const key = pair.join('');
    if (key !== this.pairKey) { this.pairKey = key; this.pairSince = now; }
    if (pair.length) {
      if (now - this.pairSince >= 120) s.alternatives = pair;
      letter = null;
      s.candidate = null;
    } else s.alternatives = [];
    s.hand_count = count;
    if (!count) {
      this.noHandsSince ??= now;
      if (now - this.noHandsSince >= 120) this.lastAuto = null;
    } else this.noHandsSince = null;
    if (letter !== this.pending) { this.pending = letter; this.pendingSince = now; this.frames = 0; }
    this.frames++;
    if (letter && letter === s.candidate) { this.seen = now; s.confidence = Math.round(confidence * 100); }
    else if (letter && this.frames >= 3 && now - this.pendingSince >= 120) {
      s.candidate = letter; this.seen = now; this.holdSince = now;
      s.confidence = Math.round(confidence * 100);
      if (letter !== this.lastAuto) this.lastAuto = null;
      if (!s.rendering_word) this.speak('candidate', letter);
    } else if (now - this.seen >= 180 || (this.noHandsSince !== null && now - this.noHandsSince >= 120)) {
      s.candidate = null; this.holdSince = null; s.confidence = 0;
    }
    s.auto_progress = 0;
    if (!s.auto_add || !s.candidate || letter !== s.candidate) { this.holdSince = null; return; }
    if (this.lastAuto === s.candidate) { s.auto_progress = 100; return; }
    this.holdSince ??= now;
    s.auto_progress = Math.min(100, Math.round((now - this.holdSince) / 12));
    if (now - this.holdSince >= 1200) { this.add(s.candidate); this.lastAuto = s.candidate; }
  }

  choices() {
    const prefix = this.s.word.split(' ').at(-1);
    if (prefix) {
      if (!/^[A-Z]+$/.test(prefix)) return [];
      const matches = this.saved.word.filter(w => w.startsWith(prefix) && w !== prefix);
      for (const word of this.vocabulary) {
        if (matches.length >= 3) break;
        if (word !== prefix && word.startsWith(prefix) && !matches.includes(word)) matches.push(word);
      }
      return matches.slice(0,3);
    }
    const prev = this.s.word.trim().split(/ +/).at(-1);
    const learned = Object.entries(this.saved.pairs[prev] || {}).sort((a,b) => b[1]-a[1] || a[0].localeCompare(b[0])).map(([word]) => word);
    return [...new Set([...learned, ...(STARTERS[prev] || [])])].slice(0,3);
  }
  add(letter) {
    if (!letter) return false;
    this.beforeChoice = null;
    this.s.word += letter;
    this.log('ADD', `Added '${letter}'`);
    return true;
  }
  state(cursor) {
    const s = this.s;
    const preview = !this.playback && !this.hwBusy && !s.hw_connected;
    return {...s, suggestions:this.choices(), saved_words:this.saved.word, phrases:this.saved.phrase, can_undo:this.beforeChoice !== null,
      active_letter:preview && s.live_enabled ? s.candidate : s.active_letter,
      active_dots:preview && s.live_enabled ? this.braille[s.candidate] || [] : s.active_dots,
      cell_mode:preview ? 'PREVIEW' : s.hw_connected ? 'HARDWARE' : 'SIMULATOR',
      speech:cursor === null ? [] : this.events.filter(e => e.id > cursor)};
  }
  compose(action, value, expected) {
    const s = this.s;
    if (expected !== s.word || typeof value !== 'string') return false;
    if (action === 'undo' && this.beforeChoice !== null) { s.word = this.beforeChoice; this.beforeChoice = null; }
    else if (action === 'letter' && s.alternatives.includes(value)) { this.add(value); s.alternatives = []; this.lastAuto = s.candidate || value; }
    else if (action === 'load' && this.saved.phrase.includes(value)) { this.beforeChoice = s.word; s.word = value; }
    else if (action === 'save-word' && /^[A-Z]+$/.test(value) && value === s.word.trimEnd().split(' ').at(-1)) this.saved.word = [...new Set([...this.saved.word,value])].sort();
    else if (action === 'save-phrase' && value.trim() && [s.word,s.last_sent].includes(value)) this.saved.phrase = [...new Set([...this.saved.phrase,value])].sort();
    else if (action === 'remove-word' || action === 'remove-phrase') { const kind = action.slice(7); this.saved[kind] = this.saved[kind].filter(v => v !== value); }
    else return false;
    this.persist();
    return true;
  }
  async send(text, paced) {
    const s = this.s;
    const raw = (text ?? s.word).toUpperCase().replace(/[^A-Z0-9 ]/g,'');
    if (!raw.trim()) return {ok:false,message:'Text is empty.'};
    if (s.hw_connected && (raw.length > 64 || (paced && !s.reader_supported))) return {ok:false,message:'ESP32 accepts 64 characters. Reader mode needs updated firmware.'};
    if (s.hw_connected && !await this.write(`${paced ? 'PACED' : 'WORD'}:${raw}`)) return {ok:false,message:'USB send failed.'};
    if (text === undefined) { s.word = ''; this.beforeChoice = null; }
    s.last_sent = raw;
    const words = raw.trim().split(/ +/);
    for (let i = 1; i < words.length; i++) {
      const pair = this.saved.pairs[words[i-1]] ||= {};
      pair[words[i]] = (pair[words[i]] || 0) + 1;
    }
    this.persist();
    this.speak('start');
    Object.assign(s,{rendering_word:raw, rendering_idx:-1, reader_wait:false, active_letter:null, active_dots:[]});
    this.lastLive = null;
    if (s.hw_connected) this.hwBusy = true;
    else {
      this.playback = {cells:brailleSequence(raw), index:0, paced, phase:'hold', deadline:0};
      this.enterCell(0);
    }
    this.log('TX', `WORD:${raw}`);
    return {ok:true,message:s.hw_connected ? `Sent '${raw}' to ESP32.` : `Simulating '${raw}'.`};
  }
  enterCell(index) {
    const playback = this.playback;
    const cell = playback.cells[index];
    if (!cell) { this.finishPlayback(); return; }
    Object.assign(playback,{index, phase:'hold', deadline:performance.now()+1500});
    Object.assign(this.s,{active_letter:cell.letter, active_dots:this.braille[cell.letter], rendering_idx:cell.index, reader_wait:false});
    if (/^[A-Z0-9]$/.test(cell.letter)) this.speak('cell',cell.letter);
  }
  finishPlayback() {
    if (this.s.rendering_word) this.speak('word',this.s.rendering_word);
    this.playback = null; this.hwBusy = false;
    Object.assign(this.s,{rendering_word:'',rendering_idx:-1,reader_wait:false,active_letter:null,active_dots:[]});
  }
  tick() {
    const now = performance.now();
    if (this.lastFrame && now - this.lastFrame > 350) { this.resetSign(); this.s.fps = 0; }
    const p = this.playback;
    if (p && now >= p.deadline) {
      if (p.phase === 'hold') { this.s.active_dots = []; p.phase = 'gap'; p.deadline = now + 300; }
      else if (p.phase === 'gap') {
        if (p.paced) { p.phase = 'wait'; this.s.reader_wait = true; }
        else this.enterCell(p.index+1);
      }
    }
    if (this.s.hw_connected && this.s.live_supported && !this.hwBusy && !this.liveWriting) {
      const letter = this.s.live_enabled && this.stream && /^[A-Z]$/.test(this.s.candidate || '') ? this.s.candidate : null;
      if (letter !== this.lastLive || (letter && now - this.lastLiveAt >= 200)) {
        this.lastLive = letter; this.lastLiveAt = now; this.liveWriting = true;
        this.write(`LIVE:${letter || ''}`).finally(() => { this.liveWriting = false; });
      }
    }
  }

  async stopOutput() {
    this.playback = null; this.hwBusy = false; this.lastLive = null;
    Object.assign(this.s,{rendering_word:'', rendering_idx:-1, reader_wait:false, live_enabled:false, active_letter:null, active_dots:[]});
    this.speak('stop');
    this.log('SYS','STOP');
    if (this.port) return this.write('STOP');
    return true;
  }

  async post(url, data = {}) {
    const s = this.s;
    let ok = true;
    switch (url) {
      case '/api/word/add': ok = this.add(s.candidate); break;
      case '/api/word/space': ok = this.add(' '); break;
      case '/api/word/backspace': this.beforeChoice = null; s.word = s.word.slice(0,-1); break;
      case '/api/word/clear': this.beforeChoice = null; s.word = ''; break;
      case '/api/word/complete':
        ok = data.text === s.word && this.choices().includes(data.choice);
        if (ok) { this.beforeChoice = s.word; s.word += data.choice.slice(s.word.split(' ').at(-1).length); }
        break;
      case '/api/word/send': return this.send(data.text, data.paced === true);
      case '/api/auto_add': s.auto_add = !s.auto_add; this.holdSince = null; s.auto_progress = 0; break;
      case '/api/live': s.live_enabled = !s.live_enabled; if (!s.live_enabled && !this.hwBusy) { s.active_letter = null; s.active_dots = []; } break;
      case '/api/hardware/connect': ok = await this.connect(); break;
      case '/api/hardware/ping': ok = s.hw_connected && await this.write('PING'); break;
      case '/api/hardware/test':
        if (s.hw_connected) { this.hwBusy = true; ok = await this.write('TEST'); }
        else { this.playback = {cells:[1,2,3,4,5,6].map(n => ({letter:`T${n}`,index:-1})),index:0,paced:false,phase:'hold',deadline:0}; for (let i=1;i<=6;i++) this.braille[`T${i}`]=[i]; this.enterCell(0); }
        break;
      case '/api/hardware/stop': ok = await this.stopOutput(); break;
      case '/api/logs/clear': s.logs = []; break;
      case '/api/reader/next': case '/api/reader/repeat':
        ok = s.reader_wait;
        if (ok) {
          const next = url.endsWith('next');
          if (s.hw_connected) { ok = await this.write(next ? 'NEXT' : 'REPEAT'); if (ok) s.reader_wait = false; }
          else this.enterCell(this.playback.index + Number(next));
        } break;
      default: ok = url.startsWith('/api/composer/') && this.compose(url.split('/').at(-1),data.value,data.text);
    }
    return {ok};
  }

  async connect() {
    if (!navigator.serial || this.connecting) return false;
    if (this.port) { await this.stopOutput(); await this.disconnect(); return true; }
    this.connecting = true;
    try {
      this.port = await navigator.serial.requestPort();
      await this.port.open({baudRate:115200});
      this.writer = this.port.writable.getWriter();
      this.reader = this.port.readable.getReader();
      this.s.hw_status = 'Checking ESP32…';
      this.readSerial(this.reader);
      for (let i=0; i<5 && !this.s.hw_connected; i++) {
        await this.write('PING');
        await new Promise(resolve => setTimeout(resolve,500));
      }
      if (!this.s.hw_connected) throw new Error('No ESP32 response. Check firmware and USB connection.');
      this.playback = null;
      this.s.live_enabled = false;
      document.getElementById('btn-connect').textContent = 'Disconnect ESP32';
      return true;
    } catch (error) { this.log('SYS',error.message); await this.disconnect(); this.s.hw_status = 'Simulator · USB connection failed'; return false; }
    finally { this.connecting = false; }
  }
  write(command) {
    const writer = this.writer;
    if (!writer) return Promise.resolve(false);
    this.writeChain = this.writeChain.then(async () => {
      if (this.writer !== writer) return false;
      try { await writer.write(new TextEncoder().encode(command+'\n')); return true; }
      catch (error) { this.log('SYS',`USB write failed: ${error.message}`); return false; }
    });
    return this.writeChain;
  }
  async readSerial(reader) {
    const decoder = new TextDecoder();
    let pending = '';
    try {
      while (this.reader === reader) {
        const {value,done} = await reader.read();
        if (done) break;
        pending += decoder.decode(value,{stream:true});
        const lines = pending.split('\n'); pending = lines.pop();
        for (const line of lines) this.serialLine(line.replace(/\r$/,''));
      }
    } catch (error) { this.log('SYS',`USB disconnected: ${error.message}`); }
    finally { reader.releaseLock(); if (this.reader === reader) { this.reader = null; await this.disconnect(); } }
  }
  async disconnect() {
    const port = this.port;
    this.port = null;
    const reader = this.reader; this.reader = null;
    if (reader) { try { await reader.cancel(); } catch {} }
    await this.writeChain;
    if (this.writer) { this.writer.releaseLock(); this.writer = null; }
    if (port) { try { await port.close(); } catch {} }
    this.hwBusy = false; this.lastLive = null;
    Object.assign(this.s,{hw_connected:false,hw_status:'Simulator',live_supported:false,reader_supported:true,rendering_word:'',rendering_idx:-1,reader_wait:false,active_letter:null,active_dots:[]});
    document.getElementById('btn-connect').textContent = 'Connect ESP32 (USB)';
  }
  serialLine(line) {
    if (!line || line.startsWith('PHONE_PASSWORD:')) return;
    const s = this.s;
    if (line === 'PONG' || line.startsWith('PONG:') || line.startsWith('READY:')) {
      if (!s.hw_connected) { s.hw_connected = true; s.live_enabled = false; s.reader_supported = false; }
      if (line.endsWith(':LIVE')) s.live_supported = true;
    }
    if (line === 'CAP:READER') s.reader_supported = true;
    if (line.startsWith('LIVE:')) {
      s.active_letter = line.split(':')[1] || null; s.active_dots = this.braille[s.active_letter] || []; return;
    }
    this.log('RX',line);
    if (line === 'READER:WAIT') s.reader_wait = true;
    else if (line.startsWith('READER:INDEX:')) { s.reader_wait = false; this.readerIndex = Number(line.split(':')[2]); }
    else if (line.startsWith('ACK:WORD:')) { this.hwBusy = true; s.rendering_word = line.slice(9); s.rendering_idx = -1; }
    else if (line.startsWith('DOT:')) {
      const [,letter,dots] = line.split(':');
      this.hwBusy = true; s.active_letter = letter; s.active_dots = (dots || '').split(',').map(Number).filter(n => n>=1 && n<=6);
      if (this.readerIndex !== undefined) { s.rendering_idx = this.readerIndex; this.readerIndex = undefined; }
      else if (!['#',';'].includes(letter)) s.rendering_idx++;
      if (/^[A-Z0-9]$/.test(letter)) this.speak('cell',letter);
    } else if (line.startsWith('TEST_DOT:')) { this.hwBusy = true; s.active_letter = `T${line.slice(9)}`; s.active_dots = [Number(line.slice(9))]; }
    else if (line.startsWith('RELEASE:')) { s.active_letter = null; s.active_dots = []; }
    else if (line.startsWith('DONE:')) this.finishPlayback();
    else if (line === 'ACK:STOP') { this.hwBusy = false; s.live_enabled = false; s.rendering_word = ''; s.rendering_idx = -1; s.reader_wait = false; s.active_letter = null; s.active_dots = []; this.speak('stop'); }
  }
}

if (typeof module !== 'undefined') module.exports = {BrowserEngine, classify, handFeatures, brailleSequence};
