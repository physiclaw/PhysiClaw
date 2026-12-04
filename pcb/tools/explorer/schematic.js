const schematic = document.querySelector('.schematic');
const sheets = [...schematic.querySelectorAll('.sheet')];
const closeSheet = schematic.querySelector('.close-sheet');
let originalSheet;
let current;
let zoom = 1;
let dragged = false;
let action;

function setZoom(scale, point) {
  zoom = Math.max(1, Math.min(scale, 8));
  current.classList.toggle('zoomed', zoom > 1);
  if (zoom === 1) {
    current.style.removeProperty('--zoom');
    current.scrollTo(0, 0);
    return;
  }

  // Center the selected detail, or keep the viewport center for keyboard zoom.
  const svg = current.querySelector('svg');
  const rect = svg.getBoundingClientRect();
  const x = ((point?.clientX ?? current.clientWidth / 2) - rect.left) / rect.width;
  const y = ((point?.clientY ?? current.clientHeight / 2) - rect.top) / rect.height;
  current.style.setProperty('--zoom', zoom);
  current.scrollTo(x * svg.clientWidth - current.clientWidth / 2,
                   y * svg.clientHeight - current.clientHeight / 2);
}

function showSheet(sheet) {
  current?.classList.remove('current', 'zoomed');
  current = sheet;
  if (current) {
    current.classList.add('current');
    setZoom(1);
    closeSheet.focus({preventScroll: true});
  } else {
    // Return to the sheet. Tab reveals its full-screen button on demand.
    originalSheet.focus({preventScroll: true});
  }
}

// Fullscreen the document so the browser can still paginate all sheets when printing.
const toggleFullscreen = setupFullscreen(schematic, expanded => {
  showSheet(expanded ? originalSheet : null);
}, document.documentElement);

for (const sheet of sheets) sheet.querySelector('.open-sheet').hidden = false;
closeSheet.addEventListener('click', toggleFullscreen);

function hideAction() {
  action?.button.classList.remove('revealed');
  action = null;
}

function revealAction(sheet, event) {
  const button = sheet.querySelector('.open-sheet');
  const rect = sheet.getBoundingClientRect();
  const size = button.offsetWidth;
  const touch = event.pointerType === 'touch';
  const gap = touch ? 18 : 8;
  const {clientX: x, clientY: y} = event;
  const view = window.visualViewport;
  const left = Math.max(view.offsetLeft, rect.left) + 4;
  const right = Math.min(view.offsetLeft + view.width, rect.right) - size - 4;
  const top = Math.max(view.offsetTop, rect.top) + 4;
  const bottom = Math.min(view.offsetTop + view.height, rect.bottom) - size - 4;
  const centerX = Math.max(left, Math.min(x - size / 2, right));
  // The cursor extends down and right. Keep the button just above its tip.
  // A fingertip covers more of the drawing, so prefer clear space above it.
  const sideY = Math.max(top, Math.min(y - size / 2 - 8, bottom));
  const above = [centerX, y - gap - size];
  const below = [centerX, y + gap];
  const beside = [x + gap, sideY];
  const opposite = [x - gap - size, sideY];
  const preferred = touch ? [above, beside, opposite, below] : [beside, opposite, above, below];
  let choices = preferred.filter(([u, v]) => u >= left && u <= right && v >= top && v <= bottom);

  // When space is tight, protect clickable references first, then other labels.
  for (const selector of ['a', 'text']) {
    if (choices.length < 2) break;
    const boxes = [...sheet.querySelectorAll(selector)].map(node => node.getBoundingClientRect());
    const clear = choices.filter(([u, v]) => !boxes.some(box =>
      u < box.right && u + size > box.left && v < box.bottom && v + size > box.top
    ));
    if (clear.length) choices = clear;
  }
  // Only a sliver of the sheet may be on screen.
  const [u, v] = choices[0] ?? [centerX, Math.max(view.offsetTop + 4, bottom)];
  button.style.setProperty('--action-x', (u - rect.left) + 'px');
  button.style.setProperty('--action-y', (v - rect.top) + 'px');
  button.classList.add('revealed');
  action = {button, x, y};
}

for (const viewport of [window, window.visualViewport]) {
  viewport.addEventListener('scroll', hideAction);
  viewport.addEventListener('resize', hideAction);
}

document.addEventListener('click', event => {
  const previous = action;
  hideAction();
  const sheet = event.target.closest('.sheet');
  if (!sheet || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest('a');
  if (link) {
    // Overview links switch sheets in place. Component links always open the PCB.
    const href = link.getAttribute('href');
    if (current && href?.startsWith('#sheet-')) {
      event.preventDefault();
      showSheet(document.getElementById(href.slice(1)));
    }
    return;
  }
  if (event.target.closest('.open-sheet')) {
    originalSheet = sheet;
    toggleFullscreen();
    return;
  }
  if (dragged || !window.getSelection().isCollapsed) return;
  if (current) {
    const detailZoom = innerWidth < 600 ? 4 : 2;
    if (event.target.closest('svg')) setZoom(zoom === 1 ? detailZoom : 1, event);
    return;
  }
  if (previous && Math.hypot(event.clientX - previous.x, event.clientY - previous.y) < 12) return;
  revealAction(sheet, event);
});

// Leave touch scrolling and component links to the browser.
schematic.addEventListener('pointerdown', event => {
  dragged = false;
  if (!current || zoom === 1 || event.pointerType !== 'mouse' || event.button !== 0) return;
  const svg = event.target.closest('svg');
  if (!svg || event.target.closest('a')) return;
  event.preventDefault();
  const sheet = current;
  const left = sheet.scrollLeft;
  const top = sheet.scrollTop;
  function pan(move) {
    const dx = move.clientX - event.clientX;
    const dy = move.clientY - event.clientY;
    if (Math.hypot(dx, dy) > 4) dragged = true;
    if (dragged) sheet.scrollTo(left - dx, top - dy);
  }
  svg.setPointerCapture(event.pointerId);
  sheet.addEventListener('pointermove', pan);
  sheet.addEventListener('lostpointercapture', () => {
    sheet.removeEventListener('pointermove', pan);
  }, {once: true});
});

document.addEventListener('keydown', event => {
  if (!isViewerShortcut(event)) return;
  const {key} = event;
  if (key === 'Escape') {
    if (!current) hideAction();
    else if (!document.fullscreenElement) toggleFullscreen();
    return;
  }
  if (!current) return;
  if (key === '+' || key === '=') return setZoom(zoom * 2);
  if (key === '-') return setZoom(zoom / 2);
  if (key === '0') return setZoom(1);

  const step = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1}[key];
  if (!step || event.shiftKey) return;
  event.preventDefault();
  if (zoom > 1) {
    const vertical = key === 'ArrowUp' || key === 'ArrowDown';
    current.scrollBy(vertical ? 0 : step * 40, vertical ? step * 40 : 0);
    return;
  }
  // Holding a key pans continuously, but changing sheets takes a new press.
  if (event.repeat) return;
  const next = sheets[sheets.indexOf(current) + step];
  if (next) showSheet(next);
});
