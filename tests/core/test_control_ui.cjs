const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const {setImmediate} = require('node:timers/promises');
const vm = require('node:vm');
const {documentFrom} = require('../studio/ui_fixture.cjs');

const filename = path.join(__dirname, '../../src/physiclaw/static/control/control.html');
const html = fs.readFileSync(filename, 'utf8');

async function openControl(initial = {}, preferences = new Map()) {
  // Expand self-closing SVG tags and bare HTML attributes for the shared DOM double.
  const document = documentFrom(html.replace(/<(\w+)([^<>]*)\/>/g, '<$1$2></$1>')
    .replace(/ (hidden|disabled)(?=\s|>)/g, ' $1="$1"'));
  const el = id => document.getElementById(id);
  document.documentElement = document.querySelector('html');
  for (const button of document.querySelectorAll('button')) {
    button.click = () => { if (!button.disabled) button.onclick(); };
  }
  for (const dialog of document.querySelectorAll('dialog')) {
    dialog.showModal = () => { dialog.open = true; };
    dialog.close = () => { dialog.open = false; };
  }
  el('phone').style.setProperty = function(key, value) { this[key] = String(value); };
  const screen = el('screen'), window = document.createElement('window');
  const drawn = [], actions = [], timers = new Map();
  screen.getContext = () => ({drawImage: image => drawn.push(image.token)});
  const rect = {left:40, top:80, width:320, height:640};
  screen.getBoundingClientRect = () => rect;
  document.elementFromPoint = (x,y) => x >= rect.left && x < rect.left + rect.width &&
    y >= rect.top && y < rect.top + rect.height ? screen : null;
  const status = {ready:true, busy:false, frame_max_age_ms:2000, clipboard_max_chars:10000,
    stream:{url:'/api/control/stream',media_type:'multipart/x-mixed-replace; boundary=physiclaw',max_fps:15},
    swipe_sizes:{s:.1, m:.3, l:.5, xl:.75, xxl:.9},
    navigation_swipes:{
      home_screen:{bbox:[.4,.96,.6,.98],direction:'up',size:'xl'},
      go_back:{bbox:[.015,.4,.025,.6],direction:'right',size:'xxl'},
    }, ...initial};
  const server = {age:0, generation:'idle-1', busyFrame:false, width:900, height:1800,
    decode:async () => {}, action:async () => ({ok:true}), statusCalls:0, streams:0, active:0,
    automatic:true, part() {
      const busy = status.busy || server.busyFrame;
      const image = (busy ? 'busy-' : 'frame-') + ++serial;
      const boundary = status.stream.media_type.split('boundary=')[1];
      const headers = ['--' + boundary,'Content-Type: image/jpeg','Content-Length: ' + image.length,
        'X-Frame-Age-Ms: ' + server.age];
      if (busy) headers.push('X-Frame-Busy: 1');
      else {
        headers.push('X-Frame-Id: ' + image);
        if (server.generation) headers.push('X-Frame-Generation: ' + server.generation);
      }
      return Buffer.from(headers.join('\r\n') + '\r\n\r\n' + image + '\r\n');
    }};
  let now = 0, serial = 0;
  const context = vm.createContext({
    document, window, AbortSignal, AbortController, Blob, Headers, TextDecoder, navigator:{language:'en'},
    localStorage:{
      getItem:key => preferences.get(key),
      setItem:(key, value) => preferences.set(key, value),
    },
    matchMedia:() => ({matches:false}),
    performance:{now:() => now},
    setTimeout(callback, delay = 0) {
      const id = Symbol();
      timers.set(id, {at:now + delay, callback});
      return id;
    },
    clearTimeout:id => timers.delete(id),
    async createImageBitmap(blob) {
      assert.equal(blob.type, 'image/jpeg');
      const token = await blob.text();
      await server.decode(token);
      return {width:server.width, height:server.height, token, close() {}};
    },
    async fetch(url, options = {}) {
      const body = options.body && JSON.parse(options.body);
      const json = value => ({ok:!value.error, json:async () => structuredClone(value)});
      switch (url) {
        case '/api/control/status':
          server.statusCalls++;
          return json(status);
        case status.stream?.url: {
          assert.equal(options.mode, 'same-origin');
          server.streams++;
          server.active++;
          const headers = new Headers({'Content-Type':status.stream.media_type});
          return {ok:true, headers, body:new ReadableStream({start(controller) {
            let timer;
            options.signal.addEventListener('abort', () => {
              server.active--;
              context.clearTimeout(timer);
              controller.error(new Error('Aborted'));
            });
            server.send = bytes => controller.enqueue(bytes);
            server.end = () => { context.clearTimeout(timer); controller.close(); };
            function tick() {
              if (!status.ready) return server.end();
              if (server.automatic) server.send(server.part());
              timer = context.setTimeout(tick, 67);
            }
            tick();
          }})};
        }
        case '/api/control/action': {
          actions.push(body);
          const before = server.generation;
          const result = await server.action();
          if (result.ok && server.generation === before) server.generation += '-next';
          const headers = new Headers({'X-Frame-Generation':result.generation ?? server.generation});
          return {...json(result), headers};
        }
        default: throw new Error('Unexpected route: ' + url);
      }
    },
  });
  async function advance(ms = 0) {
    await setImmediate();
    const end = now + ms;
    while (true) {
      const next = [...timers].sort((a,b) => a[1].at - b[1].at)[0];
      if (!next || next[1].at > end) break;
      now = next[1].at;
      timers.delete(next[0]);
      next[1].callback();
      await setImmediate();
    }
    now = end;
  }
  const emit = (node, event, data = {}) => node.listeners.get(event)({preventDefault() {}, ...data});
  const pointer = (event, x = .25, y = .75, extra = {}) => emit(screen, event,
    {pointerId:1, pointerType:'mouse', button:0, isPrimary:true,
      clientX:rect.left + rect.width*x, clientY:rect.top + rect.height*y, ...extra});
  const tap = (x,y) => { pointer('pointerdown', x,y); pointer('pointerup', x,y); };
  const click = async id => { el(id).click(); await advance(); };
  const key = (key, extra) => emit(document, 'keydown', {key, ...extra});
  const script = html.match(/<script>([\s\S]*?)<\/script>/);
  vm.runInContext(script[1], context, {filename, lineOffset:html.slice(0,script.index).split('\n').length - 1});
  await advance();
  return {el, document, window, status, server, drawn, actions, advance, emit, pointer, tap, click, key};
}

function checkControls(ui, enabled) {
  for (const name of ['home', 'back', 'clipboard']) {
    assert.ok(!ui.el(name).hidden, name + ' should stay visible');
    assert.equal(ui.el(name).disabled, !enabled, name);
  }
}

const tools = ['tap', 'swipe', 'long_press', 'double_tap'];
function checkTool(ui, selected) {
  for (const tool of tools) {
    assert.equal(ui.el(tool).getAttribute('aria-pressed'), String(tool === selected), tool);
  }
}

function checkOverlay(ui, kind = null) {
  assert.equal(ui.el('mark').hidden, !kind);
  assert.equal(ui.el('path').hidden, !['swipe','go_back','home_screen'].includes(kind));
  assert.equal(ui.el('home').classList.contains('preview'), kind === 'home_screen');
  assert.equal(ui.el('back').classList.contains('preview'), kind === 'go_back');
  if (kind) assert.equal(ui.el('gesture').dataset.kind, kind);
}

test('controls enable automatically once setup finishes and the first frame is displayed', async () => {
  const ui = await openControl({ready:false});
  assert.equal(ui.el('setup').hidden, false);
  checkControls(ui, false);
  ui.key('h');
  ui.tap();
  const first = Promise.withResolvers();
  ui.server.decode = () => first.promise;
  ui.status.ready = true;
  await ui.advance(3100);
  assert.equal(ui.el('setup').hidden, true);
  checkControls(ui, false);
  first.resolve();
  await ui.advance();
  checkControls(ui, true);
  assert.equal(ui.actions.length, 0);
});

test('the browser uses the discovered URL and the multipart boundary from the response', async () => {
  const ui = await openControl({stream:{url:'/simulator/video',
    media_type:'multipart/x-mixed-replace; boundary=simulator',max_fps:15}});
  assert.equal(ui.server.streams, 1);
  checkControls(ui, true);
});

test('an invalid status pauses input until a fresh frame arrives after reconnection', async () => {
  const ui = await openControl();
  const before = ui.drawn.at(-1);
  ui.status.ready = null;
  await ui.advance(1500);
  checkControls(ui, false);
  assert.equal(ui.el('announcement').textContent, 'Reconnecting…');
  ui.key('h');
  ui.status.ready = true;
  await ui.advance(1500);
  checkControls(ui, true);
  assert.notEqual(ui.drawn.at(-1), before);
  assert.equal(ui.actions.length, 0);
});

test('invalid swipe distances keep controls disabled until status recovers', async () => {
  for (const sizes of [{}, {s:0}, {m:1.1}, {s:'0.1'}, {s:NaN}]) {
    const ui = await openControl({swipe_sizes:sizes});
    checkControls(ui, false);
    assert.equal(ui.server.streams, 0);
    ui.status.swipe_sizes = {s:.1};
    await ui.advance(1500);
    checkControls(ui, true);
  }
});

test('multipart boundaries, headers and JPEG data can split at any byte or arrive together', async () => {
  const ui = await openControl();
  ui.server.automatic = false;
  const part = ui.server.part();
  for (const byte of part) ui.server.send(Uint8Array.of(byte));
  await ui.advance();
  assert.deepEqual(ui.drawn, ['frame-1', 'frame-2']);
  ui.server.send(Buffer.concat([ui.server.part(), ui.server.part(), ui.server.part()]));
  await ui.advance();
  assert.deepEqual(ui.drawn, ['frame-1', 'frame-2', 'frame-5']);
  ui.tap();
  assert.equal(ui.actions[0].frame, 'frame-5');
});

test('a slow decode skips intermediate images without queuing work or mismatching IDs', async () => {
  const ui = await openControl();
  const held = Promise.withResolvers(), decoded = [];
  ui.server.decode = token => { decoded.push(token); return held.promise; };
  await ui.advance(670);
  assert.deepEqual(decoded, ['frame-2']);
  assert.deepEqual(ui.drawn, ['frame-1']);
  held.resolve();
  await ui.advance();
  assert.deepEqual(decoded, ['frame-2','frame-11']);
  assert.equal(ui.drawn.at(-1), 'frame-11');
  ui.tap();
  assert.equal(ui.actions[0].frame, 'frame-11');
});

test('a busy header cancels a press and invalidates any in-flight decode before the JPEG arrives', async () => {
  const ui = await openControl();
  const held = Promise.withResolvers();
  ui.server.automatic = false;
  ui.server.decode = () => held.promise;
  ui.server.send(ui.server.part());
  await ui.advance();
  ui.pointer('pointerdown');
  ui.status.busy = true;
  const busy = ui.server.part();
  const cut = busy.indexOf('\r\n\r\n') + 4;
  ui.server.send(busy.subarray(0,cut));
  await ui.advance();
  checkControls(ui, false);
  checkOverlay(ui);
  held.resolve();
  await ui.advance();
  checkControls(ui, false);
  assert.deepEqual(ui.drawn, ['frame-1']);
  ui.server.send(busy.subarray(cut));
  await ui.advance();
  assert.equal(ui.drawn.at(-1), 'busy-3');
  ui.pointer('pointerup');
  assert.equal(ui.actions.length, 0);
});

test('a malformed, truncated or stalled stream disables input and reconnects once', async () => {
  for (const fail of [
    server => server.send(Buffer.alloc(2049, 65)),
    server => server.send(Buffer.from(server.part().toString().replace('--physiclaw','--wrong'))),
    server => server.send(Buffer.from(server.part().toString().replace('Content-Length: 7','Content-Length: 99999999'))),
    server => server.send(Buffer.from(server.part().toString().replace('X-Frame-Id:', 'Missing:'))),
    server => { server.send(server.part().subarray(0,-5)); server.end(); },
    () => {},
  ]) {
    const ui = await openControl();
    ui.server.automatic = false;
    ui.pointer('pointerdown');
    fail(ui.server);
    await ui.advance(1900);
    checkControls(ui, false);
    checkOverlay(ui);
    ui.pointer('pointerup');
    ui.server.automatic = true;
    await ui.advance(1000);
    checkControls(ui, true);
    assert.equal(ui.server.streams, 2);
    assert.equal(ui.server.active, 1);
    assert.equal(ui.actions.length, 0);
  }
});

test('the bezel follows each frame size and a resize cancels a touch at the old scale', async () => {
  const ui = await openControl();
  const screen = ui.el('screen'), phone = ui.el('phone');
  for (const [width, height] of [[722,1566], [420,820], [1566,722]]) {
    ui.pointer('pointerdown');
    Object.assign(ui.server, {width, height});
    await ui.advance(150);
    assert.deepEqual([screen.width, screen.height], [width, height]);
    assert.equal(Number(phone.style['--ratio']), width/height);
    ui.pointer('pointerup');
    assert.equal(ui.actions.length, 0);
  }
  ui.tap(.9995, .5);
  assert.deepEqual(ui.actions[0].bbox, [.9985,.499,1,.501]);
});

test('Control and hardware setup share language, theme and toggle labels', async () => {
  const preferences = new Map([['physiclaw-lang','zh'], ['physiclaw-theme','light']]);
  const ui = await openControl({}, preferences);
  assert.equal(ui.document.title, 'PhysiClaw · 手机控制');
  assert.equal(ui.document.documentElement.classList.contains('light'), true);
  assert.equal(ui.el('language').title, '切换到英文');
  assert.equal(ui.el('theme').title, '切换浅色或深色主题');
  await ui.click('language');
  await ui.click('theme');
  assert.equal(ui.el('language').title, 'Switch to Chinese');
  assert.equal(ui.el('theme').title, 'Switch between light and dark themes');
  assert.equal(preferences.get('physiclaw-lang'), 'en');
  assert.equal(preferences.get('physiclaw-theme'), 'dark');
});

test('the gesture toolbar has one status indicator with no visible instruction row', async () => {
  const ui = await openControl();
  const state = ui.el('state');
  assert.equal(state.parentElement, ui.el('palette'));
  assert.equal(state.getAttribute('role'), 'status');
  assert.equal(state.dataset.tone, 'ok');
  assert.equal(ui.el('live'), null);
  assert.equal(ui.el('screen').getAttribute('aria-describedby'), 'announcement');
  for (const tool of tools) {
    await ui.click(tool);
    assert.equal(ui.el('announcement').textContent, 'Ready');
  }
  await ui.click('language');
  assert.equal(ui.el('announcement').textContent, '就绪');
});

test('Tap works on the first click and number shortcuts only select gestures', async () => {
  const ui = await openControl();
  checkTool(ui, 'tap');
  const frame = ui.drawn.at(-1);
  ui.tap();
  await ui.advance(300);
  assert.deepEqual(ui.actions, [{action:'tap', frame, bbox:[.249,.749,.251,.751]}]);
  checkTool(ui, 'tap');
  for (const [index, tool] of tools.entries()) {
    ui.key(String(index + 1));
    checkTool(ui, tool);
  }
  await ui.advance(300);
  assert.equal(ui.actions.length, 1);
});

test('refresh, clipboard and dock navigation do not consume an unused gesture', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  const before = ui.drawn.at(-1);
  await ui.click('refresh');
  assert.notEqual(ui.drawn.at(-1), before);
  await ui.click('clipboard');
  assert.equal(ui.el('sheet').open, true);
  await ui.click('close');
  await ui.click('back');
  await ui.advance(100);
  await ui.click('home');
  assert.deepEqual(ui.actions.map(a => a.action), ['go_back','home_screen']);
  checkTool(ui, 'swipe');
});

test('mouse hover tracks the canvas immediately and hides on exit, blur, touch or motion', async () => {
  const ui = await openControl();
  const aim = ui.el('aim');
  assert.equal(aim.hidden, true);
  for (const leave of [
    () => ui.pointer('pointerleave'),
    () => ui.emit(ui.window, 'blur'),
    () => ui.pointer('pointermove', .5,.5, {pointerType:'touch'}),
  ]) {
    ui.pointer('pointerenter');
    assert.equal(aim.hidden, false);
    assert.deepEqual([aim.style.left,aim.style.top], ['25%','75%']);
    leave();
    assert.equal(aim.hidden, true);
  }
  ui.pointer('pointermove', .625,.125);
  assert.equal(aim.hidden, false);
  assert.deepEqual([aim.style.left,aim.style.top], ['62.5%','12.5%']);
  checkOverlay(ui);
  checkTool(ui, 'tap');
  for (const key of ['2','3','4','1']) {
    ui.key(key);
    assert.equal(aim.hidden, false);
    assert.deepEqual([aim.style.left,aim.style.top], ['62.5%','12.5%']);
    checkOverlay(ui);
  }
  ui.status.busy = true;
  await ui.advance(500);
  assert.equal(aim.hidden, true);
  ui.pointer('pointermove');
  assert.equal(aim.hidden, true);
  assert.equal(ui.actions.length, 0);
});

test('an MCP movement leaves the camera live and cancels pending browser input', async () => {
  const ui = await openControl();
  checkControls(ui, true);
  ui.pointer('pointerdown');
  checkOverlay(ui, 'tap');
  ui.status.busy = true;
  await ui.advance(500);
  assert.match(ui.drawn.at(-1), /^busy-/);
  checkControls(ui, false);
  checkOverlay(ui);
  ui.pointer('pointerup');
  ui.key('b');
  ui.tap();
  ui.status.busy = false;
  await ui.advance(500);
  checkControls(ui, true);
  checkTool(ui, 'tap');
  assert.equal(ui.actions.length, 0);
});

test('the Home button uses the home gesture only on an idle frame', async () => {
  const ui = await openControl({busy:true});
  await ui.click('home');
  assert.equal(ui.actions.length, 0);
  ui.status.busy = false;
  await ui.advance(500);
  const frame = ui.drawn.at(-1);
  await ui.click('home');
  assert.deepEqual(ui.actions, [{action:'home_screen', frame}]);
});

test('tapping the bottom edge sends a tap without a second Home target', async () => {
  const ui = await openControl();
  assert.equal(ui.el('indicator'), null);
  const frame = ui.drawn.at(-1);
  ui.tap(.5, .9995);
  assert.deepEqual(ui.actions, [{action:'tap', frame, bbox:[.499,.9985,.501,1]}]);
});

test('gesture help prevents pointer, wheel and keyboard input until dismissed', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  await ui.click('help');
  assert.equal(ui.el('guide').open, true);
  ui.key('1');
  checkTool(ui, 'swipe');
  ui.pointer('pointerdown');
  ui.pointer('pointerup', .25,.3);
  await ui.advance(300);
  ui.pointer('wheel', .5, .5, {deltaX:0, deltaY:120});
  await ui.advance(300);
  ui.key('h');
  ui.key('c');
  assert.ok(!ui.el('sheet').open);
  assert.equal(ui.actions.length, 0);
  await ui.click('closeGuide');
  assert.equal(ui.el('guide').open, false);
  ui.key('h');
  assert.deepEqual(ui.actions.map(action => action.action), ['home_screen']);
});

test('hiding the tab cancels pending input and returning requires a new frame', async () => {
  const ui = await openControl();
  const before = ui.drawn.at(-1);
  ui.pointer('pointerdown');
  ui.document.hidden = true;
  ui.emit(ui.document, 'visibilitychange');
  assert.equal(ui.server.active, 0);
  checkOverlay(ui);
  ui.pointer('pointerup');
  await ui.advance(3000);
  assert.equal(ui.drawn.at(-1), before);
  checkControls(ui, false);
  const image = Promise.withResolvers();
  ui.server.decode = () => image.promise;
  ui.document.hidden = false;
  ui.emit(ui.document, 'visibilitychange');
  await ui.advance(300);
  assert.equal(ui.server.active, 1);
  checkControls(ui, false);
  ui.tap();
  ui.key('h');
  image.resolve();
  await ui.advance();
  assert.notEqual(ui.drawn.at(-1), before);
  checkControls(ui, true);
  checkTool(ui, 'tap');
  assert.equal(ui.actions.length, 0);
});

test('point tools keep the original target and use the latest uninterrupted frame on release', async () => {
  const ui = await openControl();
  const expected = [];
  for (const action of ['tap','long_press','double_tap']) {
    for (const duration of [0, 600, 5000]) {
      await ui.click(action);
      checkTool(ui, action);
      const frame = ui.drawn.at(-1);
      ui.pointer('pointerdown');
      assert.equal(ui.el('aim').hidden, true);
      checkOverlay(ui, action);
      await ui.advance(duration);
      if (duration) assert.notEqual(ui.drawn.at(-1), frame);
      checkOverlay(ui, action);
      assert.deepEqual(ui.actions, expected);
      ui.pointer('pointerup', .26, .75);
      expected.push({action, frame:ui.drawn.at(-1), bbox:[.249,.749,.251,.751]});
      assert.deepEqual(ui.actions, expected);
      await ui.advance(300);
      checkTool(ui, 'tap');
      assert.equal(ui.el('aim').hidden, false);
      assert.equal(ui.el('state').dataset.tone, 'done');
      assert.equal(ui.el('state').textContent.toLowerCase(), action.replace('_',' ') + ' complete');
      assert.deepEqual(ui.actions, expected);
    }
  }
});

test('one click after a long press is an ordinary tap', async () => {
  const ui = await openControl();
  ui.key('3');
  ui.tap();
  await ui.advance(300);
  ui.tap(.5,.6);
  assert.deepEqual(ui.actions.map(a => a.action), ['long_press','tap']);
});

test('a deliberate new selection during motion survives the previous gesture finishing', async () => {
  const ui = await openControl();
  const movement = Promise.withResolvers();
  ui.server.action = () => movement.promise;
  await ui.click('double_tap');
  ui.tap();
  await ui.advance(500);
  checkTool(ui, 'double_tap');
  ui.key('2');
  movement.resolve({ok:true});
  await ui.advance(300);
  checkTool(ui, 'swipe');
  assert.match(ui.el('state').textContent, /double tap complete/i);
  assert.deepEqual(ui.actions.map(a => a.action), ['double_tap']);
});

test('a slow swipe can span the entire server frame history without changing its start', async () => {
  const ui = await openControl();
  ui.key('2');
  ui.pointer('pointerdown', .25, .75);
  ui.pointer('pointermove', .25, .65);
  await ui.advance(9000);
  assert.ok(ui.drawn.length > 64);
  checkOverlay(ui, 'swipe');
  assert.equal(ui.actions.length, 0);
  ui.pointer('pointerup', .25, .45);
  assert.deepEqual(ui.actions, [{action:'swipe', frame:ui.drawn.at(-1),
    bbox:[.249,.749,.251,.751], direction:'up', size:'m'}]);
  await ui.advance(300);
  checkTool(ui, 'tap');
  assert.equal(ui.el('state').dataset.tone, 'done');
});

test('a tool that starts and finishes between previews cancels an in-progress gesture', async () => {
  const ui = await openControl();
  for (const tool of ['long_press', 'swipe']) {
    await ui.click(tool);
    ui.pointer('pointerdown');
    ui.server.generation += '-next';
    await ui.advance(150);
    checkOverlay(ui);
    ui.pointer('pointerup', .25, tool === 'swipe' ? .45 : .75);
    checkTool(ui, tool);
    checkControls(ui, true);
    assert.equal(ui.actions.length, 0);
  }
});

test('an idle part missing its generation immediately retires the gesture and connection', async () => {
  const ui = await openControl();
  await ui.click('long_press');
  const clicked = ui.drawn.at(-1);
  ui.pointer('pointerdown');
  checkOverlay(ui, 'long_press');
  ui.server.generation = null;
  await ui.advance(300);
  assert.equal(ui.drawn.at(-1), clicked);
  ui.pointer('pointerup');
  checkControls(ui, false);
  assert.equal(ui.server.active, 0);
  checkTool(ui, 'long_press');
  assert.equal(ui.actions.length, 0);
});

test('drags and wheel input do nothing for point tools and clicks do nothing for Swipe', async () => {
  const ui = await openControl();
  for (const tool of ['tap','long_press','double_tap']) {
    await ui.click(tool);
    ui.pointer('pointerdown');
    ui.pointer('pointermove', .6,.75);
    checkOverlay(ui);
    ui.pointer('pointerup', .6,.75);
    ui.pointer('wheel', .5,.5, {deltaX:0,deltaY:120});
    await ui.advance(300);
    checkTool(ui, tool);
  }
  await ui.click('swipe');
  ui.tap();
  await ui.advance(300);
  checkOverlay(ui);
  checkTool(ui, 'swipe');
  assert.equal(ui.actions.length, 0);
});

test('changing tools cancels both a press and an accumulated wheel gesture', async () => {
  const ui = await openControl();
  await ui.click('long_press');
  ui.pointer('pointerdown');
  checkOverlay(ui, 'long_press');
  ui.key('2');
  checkTool(ui, 'swipe');
  checkOverlay(ui);
  ui.pointer('pointerup');
  ui.pointer('wheel', .5,.5, {deltaX:0,deltaY:120});
  await ui.click('tap');
  await ui.advance(300);
  checkTool(ui, 'tap');
  assert.equal(ui.actions.length, 0);
});

test('drag previews snap to server distances, stop at the canvas edge and identify system gestures', async () => {
  // Use nonstandard distances to catch hard-coded swipe sizes.
  const ui = await openControl({swipe_sizes:{s:.1, m:.4, l:.6, xl:.8, xxl:.9}});
  for (const [x, y, endX, endY, kind, angle, pixels, startX = x, startY = y] of [
    [.75, .3, .31, .31, 'swipe', 180, 128],
    [.4, .25, .41, .8, 'swipe', 90, 384],
    [.7, .4, .99, .4, 'swipe', 0, 96],
    [.5, .3, .5, .01, 'swipe', 270, 192],
    [.3, .99, .3, .69, 'home_screen', 270, 512, .5, .97],
    [.01, .4, .41, .4, 'go_back', 0, 288, .02, .5],
  ]) {
    await ui.click('swipe');
    ui.pointer('pointerdown', x, y);
    ui.pointer('pointermove', endX, endY);
    checkOverlay(ui, kind);
    const {left, top} = ui.el('gesture').style;
    assert.ok(Math.abs(parseFloat(left) - startX*100) < .01);
    assert.ok(Math.abs(parseFloat(top) - startY*100) < .01);
    const {transform, width} = ui.el('path').style;
    assert.equal(transform, 'rotate(' + angle + 'deg)');
    assert.match(width, /px$/);
    assert.ok(Math.abs(parseFloat(width) - pixels) < .01, width + ' should be ' + pixels + 'px');
    const frame = ui.drawn.at(-1);
    ui.pointer('pointerup', endX, endY);
    if (kind !== 'swipe') assert.deepEqual(ui.actions.at(-1), {action:kind,frame});
    await ui.advance(300);
    checkTool(ui, 'tap');
  }
  assert.deepEqual(ui.actions.map(a => a.action), ['swipe','swipe','swipe','swipe','home_screen','go_back']);
  assert.deepEqual(ui.actions.slice(0,4).map(a => [a.direction,a.size]),
    [['left','m'],['down','l'],['right','m'],['up','m']]);
  checkOverlay(ui);
});

test('reversing an edge drag switches between the server macro and the original pointer target', async () => {
  const ui = await openControl({navigation_swipes:{
    go_back:{bbox:[.02,.2,.04,.3],direction:'right',size:'l'},
  }});
  ui.key('2');
  ui.pointer('pointerdown', .01, .75);
  ui.pointer('pointermove', .6, .75);
  checkOverlay(ui, 'go_back');
  const origin = ui.el('gesture').style;
  assert.deepEqual([origin.left,origin.top,ui.el('path').style.width], ['3%','25%','160px']);
  ui.pointer('pointermove', .01, .45);
  checkOverlay(ui, 'swipe');
  assert.ok(Math.abs(parseFloat(origin.left)-1) < .01);
  assert.equal(origin.top,'75%');
  ui.pointer('pointerup', .01, .45);
  assert.equal(ui.actions[0].action, 'swipe');
  assert.equal(ui.actions[0].direction, 'up');
});

test('wheel bursts make one inverse swipe, preserve Shift and leave pinch zoom alone', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  const wheel = (deltaY, extra) => ui.pointer('wheel', .5,.5, {deltaX:0,deltaY,...extra});
  wheel(90);
  wheel(100);
  await ui.advance(100);
  checkTool(ui, 'tap');
  wheel(40);
  await ui.advance(300);
  await ui.click('swipe');
  wheel(-120,{shiftKey:true});
  await ui.advance(300);
  checkTool(ui, 'tap');
  await ui.click('swipe');
  wheel(-100,{ctrlKey:true});
  await ui.advance(300);
  checkTool(ui, 'swipe');
  assert.deepEqual(ui.actions.map(a => [a.action,a.direction,a.size]), [['swipe','up','m'],['swipe','right','m']]);
});

test('scrolling toward a nearby edge never sends a near-zero stroke', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  for (const [x,y,deltaX,deltaY] of [
    [.5,0,0,50], [.5,.995,0,-50], [.01,.5,50,0], [1,.5,-50,0],
  ]) {
    ui.pointer('wheel', x, y, {deltaX,deltaY});
    await ui.advance(300);
    assert.equal(ui.actions.length, 0);
    checkOverlay(ui);
    checkTool(ui, 'swipe');
  }
  ui.pointer('wheel', .01, .5, {deltaX:-50,deltaY:0});
  await ui.advance(300);
  assert.deepEqual(ui.actions.map(a => [a.action,a.direction]), [['swipe','right']]);
});

test('reselecting Swipe during trackpad inertia does not send a second gesture', async () => {
  const ui = await openControl();
  ui.key('2');
  for (let i = 0; i < 30; i++) {
    if (i === 20) ui.key('2');
    ui.pointer('wheel', .5, .5, {deltaX:0, deltaY:12});
    await ui.advance(16);
  }

  assert.deepEqual(ui.actions.map(a => a.action), ['swipe']);
  checkTool(ui, 'swipe');
});

test('cancel, blur, Escape, secondary touch and release off the canvas leave no pending gesture', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  for (const cancel of [() => ui.pointer('pointercancel'), () => ui.pointer('lostpointercapture'),
    () => ui.key('Escape'),
    () => ui.emit(ui.window,'blur'), () => ui.pointer('pointerdown',.3,.4,{pointerId:2,isPrimary:false})]) {
    ui.pointer('pointerdown');
    ui.pointer('pointermove', .6,.75);
    checkOverlay(ui, 'swipe');
    cancel();
    checkOverlay(ui);
    ui.pointer('pointerup', .6,.75);
    await ui.advance(300);
  }
  ui.pointer('pointerdown');
  ui.pointer('pointermove', .6,.75);
  ui.pointer('pointermove',1.1,.5);
  checkOverlay(ui);
  ui.pointer('pointerup',1.1,.5);
  await ui.advance(300);
  checkTool(ui, 'swipe');
  assert.equal(ui.actions.length, 0);
});

test('releasing a captured swipe in a rounded corner cancels it', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  ui.pointer('pointerdown');
  ui.pointer('pointermove', .6, .75);
  checkOverlay(ui, 'swipe');
  ui.document.elementFromPoint = () => ui.el('phone');
  ui.pointer('pointermove', .99, .01);
  checkOverlay(ui);
  ui.pointer('pointerup', .99, .01);
  assert.equal(ui.actions.length, 0);
  checkTool(ui, 'swipe');
});

test('the gesture fades while motion stays visible and input waits for a post-action frame', async () => {
  const ui = await openControl();
  await ui.click('swipe');
  const movement = Promise.withResolvers();
  ui.server.action = () => { ui.status.busy = true; return movement.promise; };
  ui.pointer('pointerdown');
  ui.pointer('pointermove', .25,.3);
  ui.pointer('pointerup', .25,.3);
  checkOverlay(ui, 'swipe');
  await ui.advance(1000);
  checkOverlay(ui);
  assert.equal(ui.el('state').dataset.tone, 'working');
  assert.match(ui.drawn.at(-1), /^busy-/);
  assert.equal(ui.el('empty').hidden, true);
  const moving = ui.drawn.at(-1);
  ui.pointer('pointerdown');
  ui.pointer('pointerup', .25,.3);
  ui.key('b');
  await ui.advance(500);
  assert.notEqual(ui.drawn.at(-1), moving);
  assert.equal(ui.el('clipboard').disabled, true);
  // The arm can finish before the camera publishes its first still image.
  ui.server.busyFrame = true;
  ui.status.busy = false;
  movement.resolve({ok:true});
  await ui.advance(500);
  assert.equal(ui.el('back').disabled, true);
  assert.notEqual(ui.el('state').dataset.tone, 'done');
  assert.match(ui.drawn.at(-1), /^busy-/);
  ui.server.busyFrame = false;
  await ui.advance(500);
  const fresh = ui.drawn.at(-1);
  assert.match(fresh, /^frame-/);
  assert.equal(ui.el('state').dataset.tone, 'done');
  assert.match(ui.el('state').textContent, /swipe complete/i);
  checkTool(ui, 'tap');
  ui.key('b');
  assert.deepEqual(ui.actions.map(a => a.action), ['swipe','go_back']);
  assert.equal(ui.actions[1].frame, fresh);
});

test('Tap complete appears briefly after success and a fresh, actionable camera frame', async () => {
  const ui = await openControl();
  const state = ui.el('state');
  const image = Promise.withResolvers();
  ui.server.decode = () => image.promise;
  ui.tap();
  assert.equal(state.dataset.tone, 'working');
  assert.equal(ui.el('screen').classList.contains('aiming'), false);
  assert.equal(ui.el('aim').hidden, true);
  assert.equal(ui.el('phone').dataset.phase, 'working');
  await ui.advance(500);
  assert.notEqual(state.dataset.tone, 'done');
  image.resolve();
  await ui.advance();
  checkControls(ui, true);
  assert.equal(state.dataset.tone, 'done');
  assert.equal(ui.el('screen').classList.contains('aiming'), true);
  assert.equal(ui.el('aim').hidden, false);
  assert.equal(ui.el('phone').dataset.phase, 'done');
  assert.match(state.textContent, /tap complete/i);
  await ui.advance(1700);
  assert.equal(state.dataset.tone, 'done');
  await ui.advance(800);
  assert.equal(state.dataset.tone, 'ok');

  ui.server.age = 2200;
  ui.tap();
  await ui.advance(500);
  checkControls(ui, false);
  assert.notEqual(state.dataset.tone, 'done');
  ui.server.age = 0;
  await ui.advance(1200);
  assert.equal(state.dataset.tone, 'ok');
});

test('completion waits for a new idle generation despite buffered pre-action frames', async () => {
  const ui = await openControl();
  const movement = Promise.withResolvers(), image = Promise.withResolvers();
  ui.server.action = () => movement.promise;
  ui.server.automatic = false;
  ui.server.decode = () => image.promise;
  const buffered = ui.server.part();
  ui.server.send(ui.server.part());
  await ui.advance();
  ui.tap();
  await ui.advance();
  movement.resolve({ok:true});
  await ui.advance();
  checkControls(ui, false);
  assert.equal(ui.drawn.length, 1);
  image.resolve();
  await ui.advance();
  ui.server.send(buffered);
  await ui.advance();
  assert.deepEqual(ui.drawn, ['frame-1']);
  checkControls(ui, false);
  ui.server.busyFrame = true;
  ui.server.send(ui.server.part());
  await ui.advance();
  assert.equal(ui.drawn.at(-1), 'busy-4');
  checkControls(ui, false);
  ui.server.busyFrame = false;
  ui.server.send(ui.server.part());
  await ui.advance();
  checkControls(ui, true);
  assert.equal(ui.drawn.at(-1), 'frame-5');
  assert.equal(ui.el('state').dataset.tone, 'done');
  assert.equal(ui.server.statusCalls, 1);
  assert.equal(ui.server.streams, 1);
});

test('an idle post-action image arriving before the reply enables control as soon as the reply arrives', async () => {
  const ui = await openControl();
  const movement = Promise.withResolvers();
  ui.server.automatic = false;
  ui.server.action = () => movement.promise;
  ui.tap();
  ui.server.generation = 'new-idle';
  ui.server.send(ui.server.part());
  await ui.advance();
  assert.equal(ui.drawn.at(-1), 'frame-2');
  checkControls(ui, false);
  movement.resolve({ok:true});
  await ui.advance();
  checkControls(ui, true);
  assert.equal(ui.el('state').dataset.tone, 'done');
  ui.tap();
  assert.equal(ui.actions[1].frame, 'frame-2');
  assert.equal(ui.server.streams, 1);
});

test('a late success cannot put a checkmark on another operation’s image', async () => {
  const ui = await openControl();
  const movement = Promise.withResolvers();
  ui.server.action = () => movement.promise;
  ui.tap();
  ui.server.generation = 'tap-result';
  await ui.advance(100);
  ui.server.generation = 'later-action';
  await ui.advance(100);
  checkControls(ui, false);
  movement.resolve({ok:true,generation:'tap-result'});
  await ui.advance();
  checkControls(ui, true);
  assert.equal(ui.el('state').dataset.tone, 'ok');
  assert.equal(ui.server.streams, 1);
  assert.equal(ui.actions.length, 1);
});

test('a long series of busy frames keeps the same stream open without polling', async () => {
  const ui = await openControl();
  ui.server.busyFrame = true;
  ui.tap();
  await ui.advance(3350);
  assert.equal(ui.drawn.length, 51);
  assert.equal(ui.server.streams, 1);
  assert.equal(ui.server.statusCalls, 1);
  checkControls(ui, false);
  ui.server.busyFrame = false;
  await ui.advance(67);
  checkControls(ui, true);
  assert.equal(ui.actions.length, 1);
});

test('a new MCP operation clears the previous gesture checkmark', async () => {
  const ui = await openControl();
  ui.tap();
  await ui.advance(250);
  assert.equal(ui.el('state').dataset.tone, 'done');
  ui.status.busy = true;
  await ui.advance(250);
  checkControls(ui, false);
  ui.status.busy = false;
  await ui.advance(250);
  checkControls(ui, true);
  assert.equal(ui.el('state').dataset.tone, 'ok');

  // Even a fast operation that never showed a busy frame changes the generation.
  ui.tap();
  await ui.advance(250);
  assert.equal(ui.el('state').dataset.tone, 'done');
  ui.server.generation += '-next';
  await ui.advance(150);
  assert.equal(ui.el('state').dataset.tone, 'ok');
  assert.equal(ui.el('phone').dataset.phase, 'ok');
});

test('a blocked camera expires input and ignores the stale image when decoding completes', async () => {
  const ui = await openControl();
  const image = Promise.withResolvers();
  ui.server.decode = () => image.promise;
  const before = ui.drawn.at(-1);
  ui.pointer('pointerdown');
  await ui.advance(2100);
  ui.pointer('pointerup');
  assert.equal(ui.el('home').disabled, true);
  image.resolve();
  await ui.advance();
  assert.equal(ui.drawn.at(-1), before);
  assert.equal(ui.actions.length, 0);
});

test('a stale frame cancels a press, and Refresh restores control without replaying', async () => {
  const ui = await openControl();
  let decodes = 0;
  ui.server.decode = () => { decodes++; };
  ui.server.age = 2200;
  ui.pointer('pointerdown');
  await ui.advance(500);
  assert.equal(decodes, 0);
  ui.pointer('pointerup');
  assert.equal(ui.el('home').disabled, true);
  assert.equal(ui.el('state').dataset.tone, 'error');
  ui.server.age = 0;
  await ui.click('refresh');
  assert.equal(decodes, 1);
  checkTool(ui, 'tap');
  assert.equal(ui.el('home').disabled, false);
  assert.equal(ui.actions.length, 0);
});

test('network failure or rejection restores Tap without clearing the error or replaying', async () => {
  for (const error of [async () => { throw new TypeError('Lost reply'); }, async () => ({error:'Old frame',code:'stale'})]) {
    const ui = await openControl();
    ui.server.action = error;
    await ui.click('double_tap');
    ui.tap();
    await ui.advance(300);
    checkTool(ui, 'tap');
    assert.notEqual(ui.el('state').dataset.tone, 'done');
    await ui.advance(3000);
    assert.equal(ui.el('notice').hidden, false);
    assert.equal(ui.el('notice').dataset.tone, 'error');
    assert.equal(ui.actions.length, 1);
    assert.equal(ui.el('home').disabled, false);
  }
});

test('action errors show localized guidance without raw MCP diagnostics', async () => {
  const ui = await openControl();
  await ui.click('language');
  for (const [code, message] of [
    ['blocked', /辅助触控/],
    ['park_failed', /未能归位/],
    ['clipboard_unconfirmed', /不要粘贴/],
    ['failed', /操作失败/],
  ]) {
    ui.server.action = async () => ({error:'Error executing tool', code});
    if (code === 'clipboard_unconfirmed') {
      ui.emit(ui.document,'paste',{clipboardData:{getData:() => '草稿'}});
      await ui.click('copy');
      assert.equal(ui.el('text').value, '草稿');
    } else ui.tap();
    await ui.advance(300);
    assert.match(ui.el('notice').textContent, message);
    assert.doesNotMatch(ui.el('notice').textContent, /Error executing tool/);
    assert.notEqual(ui.el('state').dataset.tone, 'done');
  }
});

test('clipboard keeps newlines and IME input local, and Cancel sends nothing', async () => {
  const ui = await openControl();
  await ui.click('language');
  await ui.click('clipboard');
  assert.equal(ui.el('close').textContent, '取消');
  assert.equal(ui.el('copy').disabled, true);
  ui.key('Enter',{ctrlKey:true});
  ui.el('text').value = '第一行\n第二行';
  ui.el('text').oninput();
  assert.equal(ui.el('copy').disabled, false);
  ui.key('Enter');
  ui.key('Enter',{ctrlKey:true, isComposing:true});
  assert.equal(ui.el('sheet').open, true);
  ui.status.busy = true;
  await ui.advance(200);
  assert.equal(ui.el('copy').disabled, true);
  ui.status.busy = false;
  await ui.advance(200);
  assert.equal(ui.el('copy').disabled, false);
  await ui.click('close');
  assert.equal(ui.el('sheet').open, false);
  assert.equal(ui.actions.length, 0);
});

test('clipboard uses the MCP character limit without splitting emoji or silently truncating pasted text', async () => {
  const ui = await openControl({clipboard_max_chars:3});
  const text = 'A📱手机';
  ui.emit(ui.document,'paste',{clipboardData:{getData:() => text}});
  assert.equal(ui.el('text').value, text);
  assert.equal(ui.el('tooLong').hidden, false);
  assert.match(ui.el('tooLong').textContent, /3 characters/);
  assert.equal(ui.el('copy').disabled, true);
  ui.key('Enter',{metaKey:true});
  assert.equal(ui.actions.length, 0);
  ui.el('text').value = '📱手机';
  ui.el('text').oninput();
  assert.equal(ui.el('tooLong').hidden, true);
  await ui.click('copy');
  assert.deepEqual(ui.actions.map(a => a.text), ['📱手机']);
});

test('paste opens a draft without dispatching until confirmed and never types via phone gestures', async () => {
  const ui = await openControl();
  const text = 'Hello, 手机';
  ui.emit(ui.document,'paste',{clipboardData:{getData:() => text}});
  ui.key('h');
  assert.equal(ui.el('sheet').open, true);
  assert.equal(ui.el('text').value, text);
  assert.equal(ui.actions.length, 0);
  ui.key('Enter',{metaKey:true});
  await ui.advance(300);
  assert.equal(ui.el('sheet').open, false);
  assert.equal(ui.el('text').value, '');
  assert.match(ui.el('notice').textContent, /Select Long press/);
  assert.deepEqual(ui.actions.map(a => [a.action,a.text]), [['send_to_clipboard',text]]);
});
