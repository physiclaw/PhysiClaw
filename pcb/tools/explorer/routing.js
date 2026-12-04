const board = document.querySelector('.board');
const zh = document.documentElement.lang === 'zh-CN';
const partsLink = document.querySelector('.board-meta a');
const connections = new Map();
const incident = new Map();
const contactsOf = new Map();

const figure = board.closest('.routing-figure');
const fullscreen = figure.querySelector('.fullscreen-toggle');
const enterLabel = fullscreen.textContent;
const exitLabel = zh ? '退出全屏' : 'Exit full screen';
let scrollBeforeFullscreen;

function setExpanded(expanded) {
  if (expanded === figure.classList.contains('expanded')) return;
  if (expanded) scrollBeforeFullscreen = window.scrollY;
  figure.classList.toggle('expanded', expanded);
  fullscreen.textContent = expanded ? exitLabel : enterLabel;
  fullscreen.focus({preventScroll: true});
  if (!expanded) window.scrollTo(0, scrollBeforeFullscreen);
}

fullscreen.hidden = false;
fullscreen.addEventListener('click', async () => {
  if (document.fullscreenElement === figure) return document.exitFullscreen();
  if (figure.classList.contains('expanded')) return setExpanded(false);

  setExpanded(true);
  if (!document.fullscreenEnabled) return;
  try {
    await figure.requestFullscreen();
  } catch {
    // Keep the window-sized view when the browser denies full screen.
  }
});
document.addEventListener('fullscreenchange', () => {
  setExpanded(document.fullscreenElement === figure);
});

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

function appendToGroup(groups, key, value) {
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(value);
}

for (const trace of board.querySelectorAll('.trace')) {
  appendToGroup(connections, trace.dataset.connection, trace);
  const contacts = trace.dataset.ends.split(' ').filter(Boolean).map(id => document.getElementById(id));
  contactsOf.set(trace, contacts);
  for (const contact of contacts) {
    appendToGroup(incident, contact, trace);
  }
}
const connectorTraces = new Map();
for (const connector of board.querySelectorAll('.part-hit[id^="J"]')) {
  const pads = [...connector.parentElement.querySelectorAll('.land')];
  connectorTraces.set(connector, new Set(pads.flatMap(pad => incident.get(pad) || [])));
}
const captionOf = id => document.getElementById('caption-' + id);
const modifiedClick = event => event.ctrlKey || event.metaKey || event.shiftKey || event.altKey;
const segments = [...board.querySelectorAll('.trace line')].map(line => {
  const x = line.x1.baseVal.value, y = line.y1.baseVal.value;
  const dx = line.x2.baseVal.value - x, dy = line.y2.baseVal.value - y;
  return {x, y, dx, dy, lengthSquared: dx * dx + dy * dy,
          radius: Number(line.getAttribute('stroke-width')) / 2, trace: line.parentElement};
});
let selected;
let hoveredWire;
let lastPick;
let tappedVia;

function endpointName(el) {
  if (el.matches('.land')) {
    const ref = el.closest('.footprint').dataset.ref;
    if (ref.startsWith('TP')) return ref + (zh ? ' 测试点' : ' test point');
    const {pin} = el.dataset;
    if (!pin) return ref;
    return zh ? `${ref} 引脚 ${pin}` : `${ref} pin ${pin}`;
  }
  if (el.matches('.via')) return zh ? '过孔' : 'Via';
  if (zh) return el.dataset.name === 'Junction' ? '连接点' : '走线端点';
  return el.dataset.name;
}

function connectionEnds(routes) {
  const visits = new Map();
  for (const trace of routes) {
    for (const contact of contactsOf.get(trace)) visits.set(contact, (visits.get(contact) || 0) + 1);
  }
  // A via or junction shared by two drawn legs is internal to the path.
  return [...visits.keys()].filter(el => el.matches('.land') || visits.get(el) === 1);
}

for (const routes of connections.values()) {
  const first = routes[0];
  const names = [...new Set(connectionEnds(routes).map(endpointName))];
  first.setAttribute('aria-label', [first.dataset.net, ...names].join(', '));
}

function setSelection(target) {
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
    if (target.id === 'U1') {
      highlightConnection(target.parentElement.querySelector('.land[data-pin="3"]'));
    }
  } else {
    highlightConnection(target);
  }
}

function showEndpointLabels(refs) {
  const visible = [];
  for (const ref of refs) {
    const caption = captionOf(ref);
    if (!caption) continue;
    const box = caption.querySelector('.ref-label').getBBox();
    if (visible.some(other => box.x < other.x + other.width && other.x < box.x + box.width &&
                              box.y < other.y + other.height && other.y < box.y + box.height)) {
      continue;
    }
    caption.classList.add('net-label');
    visible.push(box);
  }
}

function highlightConnection(wire) {
  const isTrace = wire.matches('.trace');
  const seeds = isTrace ? [wire] : incident.get(wire) || [];
  // Keep the selected traces first when endpoint labels compete for space.
  const routes = new Set(seeds);
  for (const seed of seeds) {
    for (const trace of connections.get(seed.dataset.connection)) routes.add(trace);
  }

  const contacts = new Set(isTrace ? [] : [wire]);
  for (const trace of routes) {
    trace.classList.add('on-net');
    for (const contact of contactsOf.get(trace)) contacts.add(contact);
  }
  const refs = new Set();
  for (const contact of contacts) {
    contact.classList.add('on-net');
    const footprint = contact.closest('.footprint');
    if (!footprint) continue;
    footprint.classList.add('connected');
    refs.add(footprint.dataset.ref);
  }
  showEndpointLabels(refs);
  board.classList.add('net-active');
}

function followFragment() {
  let target = document.getElementById(location.hash.slice(1));
  if (target?.id === 'parts') return;
  if (target?.matches('.refs a')) target = document.getElementById(target.hash.slice(1));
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
  previewWire(event.target.matches(':focus-visible') ? event.target : null);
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
document.querySelector('.drawing').addEventListener('click', event => {
  const via = event.detail && tappedVia;
  tappedVia = null;
  if (modifiedClick(event)) return;
  if (via) {
    event.preventDefault();
    selectInPlace(via);
    return;
  }
  if (!board.contains(event.target)) {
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
  if (event.target.matches('.trace, .via') && (event.key === 'Enter' || event.key === ' ')) {
    event.preventDefault();
    selectInPlace(event.target);
  }
});
// Loading a #reference can focus its SVG link without any keyboard navigation.
document.addEventListener('pointerdown', () => board.classList.remove('tab-navigation'));
document.addEventListener('keydown', event => {
  if (event.key === 'Tab') board.classList.add('tab-navigation');
  if (event.key !== 'Escape') return;
  if (figure.classList.contains('expanded')) {
    if (!document.fullscreenElement) setExpanded(false);
    return;
  }
  if (selected) selectInPlace(null);
  else previewWire(null);
});
window.addEventListener('hashchange', followFragment);
followFragment();
