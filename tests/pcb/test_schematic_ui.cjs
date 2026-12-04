const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');

function viewer() {
  const events = {};
  const pans = [];
  let focused;
  let visible;
  const svg = {
    clientWidth: 800, clientHeight: 600,
    getBoundingClientRect: () => ({left: 0, top: 0, width: 800, height: 600}),
  };
  const sheets = [1, 2, 3].map(page => {
    const button = {focus() { focused = 'open'; }};
    return {
      page, clientWidth: 800, clientHeight: 600,
      focus() { focused = page; },
      classList: {
        add(name) { if (name === 'current') visible = page; },
        remove(name) { if (name === 'current') visible = undefined; },
        toggle() {},
      },
      style: {setProperty() {}, removeProperty() {}},
      querySelector: selector => selector === 'svg' ? svg : button,
      scrollBy: (x, y) => pans.push([x, y]), scrollTo() {},
    };
  });
  const close = {focus() { focused = 'close'; }, addEventListener() {}};
  const main = {
    querySelectorAll: () => sheets, querySelector: () => close, addEventListener() {},
    classList: {contains() { return this.expanded; }, toggle(name, value) { this.expanded = value; }},
  };
  const document = {
    documentElement: {}, querySelector: () => main,
    addEventListener(name, handler) { events[name] = handler; },
  };
  const window = {addEventListener() {}, visualViewport: {addEventListener() {}}, scrollTo() {}};
  const context = vm.createContext({document, window});
  for (const file of ['fullscreen.js', 'schematic.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../../pcb/tools/explorer', file), 'utf8'), context);
  }
  return {
    document, pans, focus: () => focused, page: () => visible,
    open() {
      events.click({target: {closest: selector => ({'.sheet': sheets[1], '.open-sheet': true})[selector]}});
    },
    key(key, options = {}) {
      let handled = false;
      events.keydown({key, ...options, preventDefault() { handled = true; }});
      return handled;
    },
  };
}

test('sheet arrows stop at the ends and preserve browser shortcuts and focus', () => {
  const reader = viewer();
  assert.equal(reader.key('ArrowDown'), false);
  reader.open();
  assert.equal(reader.focus(), 'close');
  for (const modifier of ['shiftKey', 'ctrlKey', 'altKey', 'metaKey', 'isComposing', 'defaultPrevented']) {
    assert.equal(reader.key('ArrowDown', {[modifier]: true}), false);
    assert.equal(reader.page(), 2);
  }
  assert.equal(reader.key('ArrowDown', {repeat: true}), true);
  assert.equal(reader.page(), 2);
  for (const [key, page] of [['Up', 1], ['Left', 1], ['Right', 2], ['Down', 3], ['Down', 3]]) {
    assert.equal(reader.key('Arrow' + key), true);
    assert.equal(reader.page(), page);
  }
  reader.key('Escape');
  assert.equal(reader.focus(), 2);
  assert.equal(reader.key('ArrowUp'), false);
});

test('zoomed arrows pan continuously until fit is restored', () => {
  const reader = viewer();
  reader.open();
  reader.key('+', {shiftKey: true});
  for (const key of ['Up', 'Down', 'Left', 'Right']) reader.key('Arrow' + key, {repeat: true});
  assert.deepEqual(reader.pans, [[0, -40], [0, 40], [-40, 0], [40, 0]]);
  assert.equal(reader.page(), 2);
  reader.key('0');
  reader.key('ArrowDown');
  assert.equal(reader.page(), 3);
});

test('a delayed fullscreen request cannot reopen a dismissed sheet', async () => {
  const reader = viewer();
  const doc = reader.document;
  let grant;
  doc.fullscreenEnabled = true;
  doc.documentElement.requestFullscreen = () => new Promise(resolve => { grant = resolve; });
  doc.exitFullscreen = () => { doc.fullscreenElement = null; };
  reader.open();
  reader.key('Escape');
  doc.fullscreenElement = doc.documentElement;
  grant();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(doc.fullscreenElement, null);
  assert.equal(reader.page(), undefined);
});
