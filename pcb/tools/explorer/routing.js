const board = /** @type {SVGSVGElement} */ (document.querySelector('.board'));
const zh = document.documentElement.lang === 'zh-CN';
const partsLink = document.querySelector('.board-meta a');
/** @typedef {{trace: SVGGElement, contacts: Element[], d: string,
 *             length: number, offset: number, reverse?: boolean}} Run */
/** @type {Map<string, Run[]>} */
const connections = new Map();
/** @type {Map<Element, SVGGElement[]>} */
const incident = new Map();
const segments = [];

const figure = board.closest('.routing-figure');
const fullscreen = /** @type {HTMLButtonElement} */ (figure.querySelector('.fullscreen-toggle'));
const enterLabel = fullscreen.textContent;
const exitLabel = zh ? '退出全屏' : 'Exit full screen';
const toggleFullscreen = setupFullscreen(figure, expanded => {
  fullscreen.textContent = expanded ? exitLabel : enterLabel;
  fullscreen.focus({preventScroll: true});
});
fullscreen.hidden = false;
fullscreen.addEventListener('click', toggleFullscreen);

for (const part of document.querySelectorAll('.part-number')) {
  const value = part.textContent;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'copy-part';
  button.setAttribute('aria-label', (zh ? '复制 ' : 'Copy ') + value);
  let reset;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(value);
      button.textContent = '✓';
      clearTimeout(reset);
      reset = setTimeout(() => { button.textContent = ''; }, 1500);
    } catch {
      window.prompt(zh ? '请手动复制料号' : 'Copy part number manually', value);
    }
  });
  part.append(button);
}

/**
 * @template K, V
 * @param {Map<K, V[]>} groups
 * @param {K} key
 * @param {V} value
 */
function appendToGroup(groups, key, value) {
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(value);
}

const refOf = el => el.closest('.footprint')?.dataset.ref;
const isDriverUart = net => net === 'TMC_TX' || net === 'TMC_BUS';
/** @type {Run[]} */
const driverUart = [];
const traces = /** @type {NodeListOf<SVGGElement>} */ (board.querySelectorAll('.trace'));
for (const trace of traces) {
  const {connection, net, ends, offset} = trace.dataset;
  const contacts = ends.split(' ').filter(Boolean).map(id => board.getElementById(id));
  for (const contact of contacts) appendToGroup(incident, contact, trace);

  // Use the same ordered copper segments for hit testing and pulse playback.
  let d = '', length = 0;
  for (const line of trace.querySelectorAll('line')) {
    const x = Number(line.getAttribute('x1')), y = Number(line.getAttribute('y1'));
    const x2 = Number(line.getAttribute('x2')), y2 = Number(line.getAttribute('y2'));
    const dx = x2 - x, dy = y2 - y;
    const lengthSquared = dx * dx + dy * dy;
    segments.push({x, y, dx, dy, lengthSquared, trace, radius: Number(line.getAttribute('stroke-width')) / 2});
    if (!d) d = `M${x} ${y}`;
    d += `L${x2} ${y2}`;
    length += Math.sqrt(lengthSquared);
  }
  const run = {trace, contacts, d, length, offset: Number(offset)};
  appendToGroup(connections, connection, run);
  if (isDriverUart(net)) driverUart.push(run);
}
const connectorTraces = new Map();
for (const connector of board.querySelectorAll('.part-hit[id^="J"]')) {
  const pads = [...connector.parentElement.querySelectorAll('.land')];
  connectorTraces.set(connector, new Set(pads.flatMap(pad => incident.get(pad) || [])));
}
const captionOf = id => document.getElementById('caption-' + id);
const modifiedClick = event => event.ctrlKey || event.metaKey || event.shiftKey || event.altKey;
let selected;
let hoveredWire;
let lastPick;
let tappedVia;

function endpointName(el) {
  if (el.matches('.land')) {
    const ref = refOf(el);
    if (ref.startsWith('TP')) return ref + (zh ? ' 测试点' : ' test point');
    const {pin} = el.dataset;
    if (!pin) return ref;
    return zh ? `${ref} 引脚 ${pin}` : `${ref} pin ${pin}`;
  }
  if (el.matches('.via')) return zh ? '过孔' : 'Via';
  if (zh) return el.dataset.name === 'Junction' ? '连接点' : '走线端点';
  return el.dataset.name;
}

/** @param {Run[]} runs */
function connectionEnds(runs) {
  const visits = new Map();
  for (const {contacts} of runs) {
    for (const contact of contacts) visits.set(contact, (visits.get(contact) || 0) + 1);
  }
  // A via or junction shared by two drawn legs is internal to the path.
  return [...visits.keys()].filter(el => el.matches('.land') || visits.get(el) === 1);
}

for (const runs of connections.values()) {
  const first = runs[0].trace;
  const names = [...new Set(connectionEnds(runs).map(endpointName))];
  const {net} = first.dataset;
  first.setAttribute('aria-label', [net, ...names].join(', '));
  if (isDriverUart(net)) {
    first.setAttribute('aria-description', zh
      ? 'U3 向两个驱动器发送数据，随后 X 轴和 Y 轴驱动器依次回复 U3。'
      : 'U3 transmits to both drivers. The X and Y drivers reply in turn.');
  }
}

/**
 * Ease the whole trip together so the pulse never restarts at a via or fork.
 * @param {Run[]} runs
 * @param {number} delay Seconds before playback starts.
 * @returns {number} Travel time in seconds.
 */
function drawRoute(runs, delay = 0) {
  const start = Math.min(...runs.map(run => run.offset));
  const span = Math.max(...runs.map(run => run.offset + run.length)) - start;
  const pulse = Math.min(1.3, span / 3);
  const distance = span + pulse;
  const duration = Math.max(1.15, distance / 19);
  for (const {trace, d, offset, length, reverse} of runs) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('class', 'flow');
    path.setAttribute('d', d);
    // The leading edge is at the opposite end of the dash on the way back.
    const before = offset - start;
    path.style.setProperty('--offset', (reverse ? -before - length : before + pulse) + 'px');
    path.style.setProperty('--sweep', (reverse ? -distance : distance) + 'px');
    path.style.strokeDasharray = pulse + ' ' + distance;
    path.style.animationDuration = duration + 's';
    if (delay) path.style.animationDelay = delay + 's';
    trace.append(path);
  }
  return duration;
}

// Trace each UART path through the actual junctions, including inline test pads.
// Bus contacts are ordered away from the series resistor.
const tx = driverUart.find(run => run.trace.dataset.net === 'TMC_TX');
const bus = driverUart.filter(run => run !== tx);
const series = tx.contacts.map(refOf).find(ref => ref?.startsWith('R'));
const resistor = /** @type {SVGGeometryElement} */ (board.querySelector(`#fill-${series} .component-center`));
resistor.classList.add('uart-series');
const drivers = bus.flatMap(run => run.contacts.map(refOf))
  .filter(ref => ref?.startsWith('U') && ref !== 'U3')
  .sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));

function busPath(from, to) {
  const start = bus.flatMap(run => run.contacts).find(el => refOf(el) === from);
  const pending = [{at: start, path: [], offset: 0}];
  const seen = new Set();
  while (pending.length) {
    const {at, path, offset} = pending.shift();
    if (refOf(at) === to) return path;
    if (seen.has(at)) continue;
    seen.add(at);
    for (const run of bus) {
      const [a, b] = run.contacts;
      if (at !== a && at !== b) continue;
      pending.push({at: at === a ? b : a, offset: offset + run.length,
        path: [...path, {...run, offset, reverse: at === b}]});
    }
  }
  throw new Error(`No UART route from ${from} to ${to}`);
}
const split = tx.length + resistor.getTotalLength();
const command = [{...tx, offset: 0}];
for (const driver of drivers) {
  for (const run of busPath(series, driver)) {
    if (!command.some(item => item.trace === run.trace)) command.push({...run, offset: split + run.offset});
  }
}
const [xReply, yReply] = drivers.map(driver => busPath(driver, 'U3'));

function setSelection(target) {
  for (const el of board.querySelectorAll('.flow')) el.remove();
  previewWire(null);
  lastPick = null;
  for (const el of board.querySelectorAll('.selected, .on-net, .connected, .net-label')) {
    el.classList.remove('selected', 'on-net', 'connected', 'net-label');
  }
  selected?.removeAttribute('aria-current');
  if (selected?.matches('.part-hit')) {
    document.getElementById('bom-' + selected.id)?.removeAttribute('aria-current');
  }
  selected = target;
  board.classList.remove('net-active');
  partsLink.setAttribute('href', '#parts');
  if (!target) return;
  if (target.matches('.part-hit')) {
    target.parentElement.classList.add('selected');
    document.getElementById('fill-' + target.id)?.classList.add('selected');
    captionOf(target.id).classList.add('selected');
    target.setAttribute('aria-current', 'location');
    const reference = document.getElementById('bom-' + target.id);
    if (reference) {
      reference.setAttribute('aria-current', 'location');
      partsLink.setAttribute('href', '#' + reference.id);
    }
    // Selecting the regulator also shows its input supply path.
    if (target.id === '@BUCK_REF@') {
      highlightConnection(target.parentElement.querySelector('.land[data-pin="@VIN_PIN@"]'));
    }
  } else {
    highlightConnection(target);
  }
}

/** @param {Set<string>} refs */
function showEndpointLabels(refs) {
  const visible = [];
  for (const ref of refs) {
    const caption = captionOf(ref);
    if (!caption) continue;
    const label = /** @type {SVGTextElement} */ (caption.querySelector('.ref-label'));
    const box = label.getBBox();
    if (visible.some(other => box.x < other.x + other.width && other.x < box.x + box.width &&
                              box.y < other.y + other.height && other.y < box.y + box.height)) {
      continue;
    }
    caption.classList.add('net-label');
    visible.push(box);
  }
}

/** @param {SVGElement} wire @returns {Run[]} */
function connectedRuns(wire) {
  if (wire.matches('.trace')) return connections.get(wire.dataset.connection);
  // A pad or via can join multiple independently selectable branches.
  const ids = new Set((incident.get(wire) || []).map(trace => trace.dataset.connection));
  return [...ids].flatMap(id => connections.get(id));
}

/** @param {SVGElement} wire */
function highlightConnection(wire) {
  const uart = isDriverUart(wire.dataset.net);
  const runs = uart ? driverUart : connectedRuns(wire);
  // Give the selected contacts priority when labels would overlap.
  const selectedRun = runs.find(run => run.trace === wire);
  const contacts = new Set(selectedRun ? selectedRun.contacts : [wire]);
  for (const {trace, contacts: ends} of runs) {
    trace.classList.add('on-net');
    for (const end of ends) contacts.add(end);
  }
  const refs = new Set();
  for (const contact of contacts) {
    contact.classList.add('on-net');
    const footprint = contact.closest('.footprint');
    if (!footprint) continue;
    footprint.classList.add('connected');
    refs.add(footprint.getAttribute('data-ref'));
  }
  showEndpointLabels(refs);
  if (runs.length) {
    const steps = uart ? [command, xReply, yReply] : [runs];
    let delay = 0;
    for (const step of steps) delay += drawRoute(step, delay) + 0.18;
  }
  board.classList.add('net-active');
}

function followFragment() {
  let target = document.getElementById(location.hash.slice(1));
  if (target?.id === 'parts') return;
  if (target instanceof HTMLAnchorElement && target.matches('.refs a')) target = document.getElementById(target.hash.slice(1));
  setSelection(target?.matches('.part-hit') ? target : null);
}

function selectInPlace(target) {
  setSelection(target);
  // Keep the drawing still when selecting on the board. BOM links jump to the part.
  const url = new URL(location.href);
  url.hash = target?.matches('.part-hit') ? target.id : '';
  if (url.href !== location.href) history.replaceState(history.state, '', url);
}

function nearbyTraces(event, part, allowed) {
  const matrix = board.getScreenCTM();
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  let distance = (event.pointerType === 'touch' ? 14 : 8) / Math.hypot(matrix.a, matrix.b);
  if (part && !allowed) {
    // Leave room to pick the body of a small component between its leads.
    const hit = part.firstElementChild;
    distance = Math.min(distance, Math.min(hit.width.baseVal.value, hit.height.baseVal.value) / 6);
  }
  const hits = new Map();
  // Measure from the copper edge so both narrow signal traces and power traces are easy to hit.
  for (const segment of segments) {
    if (allowed && !allowed.has(segment.trace)) continue;
    const x = point.x - segment.x, y = point.y - segment.y;
    const projection = segment.lengthSquared ? (x * segment.dx + y * segment.dy) / segment.lengthSquared : 0;
    const t = Math.max(0, Math.min(1, projection));
    const edge = Math.hypot(x - t * segment.dx, y - t * segment.dy) - segment.radius;
    if (edge >= distance) continue;
    const id = segment.trace.dataset.connection;
    const nearest = hits.get(id);
    if (!nearest || edge < nearest.edge) hits.set(id, {edge, trace: segment.trace});
  }
  return [...hits.values()].sort((a, b) => a.edge - b.edge).map(hit => hit.trace);
}

function copperAt(x, y) {
  return document.elementsFromPoint(x, y).find(el => el.matches('.land, .via, .trace line'));
}

function wireChoices(event, part, includeAlternates = true) {
  // A footprint's transparent click area can cover both copper and the gap beside it.
  const painted = part ? copperAt(event.clientX, event.clientY) : event.target;
  const direct = painted?.closest('.trace, .via');
  if (direct) {
    if (direct.matches('.via') || !includeAlternates) return [direct];
    // At a crossing the first pick belongs to the copper drawn on top.
    const nearby = nearbyTraces(event, part);
    return [direct, ...nearby.filter(trace => trace.dataset.connection !== direct.dataset.connection)];
  }

  const connectedTraces = connectorTraces.get(part);
  if (painted?.matches('.land')) return painted.dataset.net && (!part || connectedTraces) ? [painted] : [];
  if (!part && !event.target.matches('.substrate')) return [];
  return nearbyTraces(event, part, connectedTraces);
}

function isRepeatPick(event) {
  if (!lastPick) return false;
  const tolerance = event.pointerType === 'touch' ? 8 : 3;
  return Math.hypot(event.clientX - lastPick.x, event.clientY - lastPick.y) <= tolerance;
}

function pickAt(choices, repeat) {
  const first = choices[0];
  if (!repeat || choices.length < 2 || first.dataset.connection !== lastPick.first) return first;
  const index = choices.findIndex(trace => trace.dataset.connection === lastPick.selected);
  return choices[(index + 1) % choices.length];
}

function previewWire(target) {
  const wire = target?.matches('.trace, .via') ? target : null;
  if (wire === hoveredWire) return;
  hoveredWire?.classList.remove('wire-hover');
  hoveredWire = wire;
  wire?.classList.add('wire-hover');
  board.classList.toggle('over-wire', Boolean(wire));
}

board.addEventListener('pointermove', event => {
  if (!(event.target instanceof Element)) return;
  if (event.pointerType === 'touch' || event.buttons || event.target.matches('.board-name')) {
    previewWire(null);
    return;
  }
  const repeat = isRepeatPick(event);
  const choices = wireChoices(event, event.target.closest('.part-hit'), repeat);
  previewWire(pickAt(choices, repeat));
});
for (const type of ['pointerdown', 'pointercancel', 'pointerleave', 'focusout']) {
  board.addEventListener(type, () => previewWire(null));
}
board.addEventListener('focusin', event => {
  previewWire(event.target instanceof Element && event.target.matches(':focus-visible') ? event.target : null);
});

// Pointer selection is painted on the copper. Keep keyboard focus on the tab path.
board.addEventListener('mousedown', event => {
  if (event.button === 0 && !modifiedClick(event)) event.preventDefault();
});
// A mobile browser may move the synthesized click from a small via onto a nearby link.
board.addEventListener('pointerdown', () => { tappedVia = null; });
board.addEventListener('pointerup', event => {
  if (event.pointerType !== 'touch' || !event.isPrimary) return;
  tappedVia = copperAt(event.clientX, event.clientY)?.closest('.via');
});
const drawing = /** @type {HTMLElement} */ (document.querySelector('.drawing'));
drawing.addEventListener('click', event => {
  const via = event.detail && tappedVia;
  tappedVia = null;
  if (modifiedClick(event)) return;
  if (via) {
    event.preventDefault();
    selectInPlace(via);
    return;
  }
  if (!(event.target instanceof Element) || !board.contains(event.target)) {
    selectInPlace(null);
    return;
  }
  if (event.target.matches('.board-name')) {
    selectInPlace(document.getElementById(event.target.parentElement.dataset.ref));
    return;
  }
  const part = event.target.closest('.part-hit');
  const choices = event.detail ? wireChoices(event, part) : [event.target.closest('.trace, .via')];
  const wire = pickAt(choices, isRepeatPick(event));
  event.preventDefault();
  selectInPlace(wire || part);
  if (choices.length > 1) {
    lastPick = {
      x: event.clientX, y: event.clientY,
      first: choices[0].dataset.connection, selected: wire.dataset.connection,
    };
  }
});
board.addEventListener('keydown', event => {
  if (event.key !== 'Enter' && event.key !== ' ') return;
  if (event.target instanceof Element && event.target.matches('.trace, .via')) {
    event.preventDefault();
    selectInPlace(event.target);
  }
});
// Loading a #reference can focus its SVG link without any keyboard navigation.
document.addEventListener('pointerdown', () => board.classList.remove('tab-navigation'));
document.addEventListener('keydown', event => {
  if (event.key === 'Tab') board.classList.add('tab-navigation');
  if (event.key !== 'Escape' || !isViewerShortcut(event)) return;
  if (figure.classList.contains('expanded')) {
    if (!document.fullscreenElement) toggleFullscreen();
    return;
  }
  if (selected) selectInPlace(null);
  else previewWire(null);
});
window.addEventListener('hashchange', followFragment);
followFragment();
