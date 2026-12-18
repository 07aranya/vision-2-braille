import { readFileSync, writeFileSync, mkdirSync, cpSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('.', import.meta.url));
const output = join(root, 'docs');
mkdirSync(output, { recursive: true });

// Read the existing protocol-4 NumPy buffers without executing pickle code.
// Validate the supported KNeighborsClassifier layout before exporting it.
const pickle = readFileSync(join(root, 'model/classifier.pkl'));
function field(name) {
  const marker = Buffer.concat([Buffer.from([0x8c, name.length]), Buffer.from(name), Buffer.from([0x94])]);
  const index = pickle.indexOf(marker);
  if (index < 0) throw new Error(`Unsupported classifier layout: missing ${name}`);
  return index + marker.length;
}
function arrayBytes(name, dtype) {
  const start = field(name);
  const metadata = pickle.subarray(start, start + 100);
  const bytes = metadata.indexOf(Buffer.from([0x74, 0x94, 0x62, 0x89, 0x42]));
  if (bytes < 0 || !metadata.subarray(0, bytes).includes(Buffer.from(dtype))) throw new Error(`Unsupported ${name} array layout`);
  const length = pickle.readUInt32LE(start + bytes + 5);
  const offset = start + bytes + 9;
  if (offset + length > pickle.length) throw new Error(`Truncated ${name} array`);
  return pickle.subarray(offset, offset + length);
}
if (pickle[0] !== 0x80 || pickle[1] !== 4 || !pickle.includes(Buffer.from('KNeighborsClassifier')) || pickle[field('n_neighbors')] !== 0x4b || pickle[field('n_neighbors') + 1] !== 5 || !pickle.includes(Buffer.from('euclidean')) || !pickle.includes(Buffer.from('uniform'))) throw new Error('Expected a protocol-4 uniform 5-NN Euclidean classifier');
const labelsStart = field('classes_'), labelsEnd = field('_y');
const labels = pickle.subarray(labelsStart, labelsEnd);
const classes = [...labels.toString('latin1').matchAll(/\x8c\x01([A-Z0-9])\x94/g)].map(match => match[1]);
if (!classes.length || classes.join('') !== [...new Set(classes)].sort().join('')) throw new Error('Unexpected class labels');
const targets = arrayBytes('_y', 'i8');
const features = arrayBytes('_fit_X', 'f8');
const sampleCount = targets.length / 8;
if (!Number.isInteger(sampleCount) || sampleCount < 5 || features.length !== sampleCount * 126 * 8) throw new Error('Unexpected classifier dimensions');
const model = Buffer.alloc(sampleCount * 127 * 8);
for (let index = 0; index < sampleCount; index++) {
  const label = Number(targets.readBigInt64LE(index * 8));
  if (label < 0 || label >= classes.length) throw new Error('Invalid class index');
  const offset = index * 127 * 8;
  model.writeDoubleLE(label, offset);
  features.copy(model, offset + 8, index * 126 * 8, (index + 1) * 126 * 8);
}
writeFileSync(join(output, 'model.bin'), model);
writeFileSync(join(output, 'model.json'), JSON.stringify({ classes, samples: sampleCount }));
cpSync(join(root, 'data/completion_words.txt'), join(output, 'completion_words.txt'));
cpSync(join(root, 'dashboard/static'), join(output, 'static'), { recursive: true });
const css = join(output, 'static/workbench.css');
writeFileSync(css, readFileSync(css, 'utf8').replaceAll('/static/', './').concat('\n.viewport canvas {width:100%;height:auto;aspect-ratio:auto 4/3;display:block;}\n.camera-controls {margin-top:8px;display:flex;gap:8px;align-items:center;}\n'));

let html = readFileSync(join(root, 'dashboard/templates/index.html'), 'utf8').replaceAll('\r\n', '\n');
html = html.replaceAll('/static/', './static/').replace('?v={{ css_version }}', '');
html = html.replace(/\{% for letter[\s\S]*?\{% endfor %\}/, [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map((letter, i) => `<figure><span role="img" aria-label="ISL sign for ${letter}" style="background-position-x:${i * 4}%"></span><figcaption>${letter}</figcaption></figure>`).join('\n'));
html = html.replace(/\{% for dot[\s\S]*?\{% endfor %\}/, [1,4,2,5,3,6].map(dot => `<div id="socket-${dot}" class="pin-socket"><i class="pin-plunger"></i></div>`).join('\n'));
html = html.replace('<img src="/video_feed" alt="Live hand tracking feed">', '<canvas id="camera-canvas" width="640" height="480" aria-label="Live hand tracking feed"></canvas><video id="camera-video" playsinline muted hidden></video>');
html = html.replace('<div class="telemetry">', '<div class="camera-controls"><button id="btn-camera" class="primary" type="button">Start camera</button><span class="label">Camera processing stays on your device.</span></div><div class="telemetry">');
html = html.replace('Checking ESP32…', 'Simulator').replace('Camera starting…', 'Camera off').replace('Auto-detect or COM3...', 'Choose USB device').replace('<input aria-label="Serial port" id="port-input" type="text" placeholder="Choose USB device" style="flex:1;">', '<input id="port-input" type="hidden" value="">').replace('Connect / Scan', 'Connect ESP32 (USB)');
html = html.replace('  <script>\n    const BRAILLE', '  <script src="./engine.js"></script>\n  <script>\n    const BRAILLE');
html = html.replace(/const res = await fetch\(url, \{[\s\S]*?return await res.json\(\);/, 'return await browserEngine.post(url, data);');
html = html.replace('const res = await fetch("/api/state" + query, { cache: "no-store" });\n        const s = await res.json();', 'const s = browserEngine.state(speechCursor);');
html = html.replace('    pollState();', '    const browserEngine = new BrowserEngine(BRAILLE);\n    browserEngine.initialize();\n    pollState();');
if (/\{%|\{\{|fetch\("\/api|\/video_feed/.test(html)) throw new Error('Unconverted Flask markup');
writeFileSync(join(output, 'index.html'), html);
writeFileSync(join(output, '.nojekyll'), '');
console.log(`Built static dashboard with ${sampleCount} samples across ${classes.length} classes.`);
