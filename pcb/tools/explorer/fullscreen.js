function isViewerShortcut(event) {
  return !event.defaultPrevented && !event.isComposing &&
    !event.altKey && !event.metaKey && !event.ctrlKey;
}

function setupFullscreen(view, onChange, target = view) {
  let scrollBeforeFullscreen;

  function setExpanded(expanded) {
    if (expanded === view.classList.contains('expanded')) return;
    if (expanded) scrollBeforeFullscreen = window.scrollY;
    view.classList.toggle('expanded', expanded);
    onChange(expanded);
    if (!expanded) window.scrollTo(0, scrollBeforeFullscreen);
  }

  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement !== target) setExpanded(false);
  });

  return async function toggleFullscreen() {
    if (document.fullscreenElement === target) return document.exitFullscreen();
    if (view.classList.contains('expanded')) return setExpanded(false);

    setExpanded(true);
    if (!document.fullscreenEnabled) return;
    try {
      await target.requestFullscreen();
      // The user may have already closed the window-sized view while permission was pending.
      if (!view.classList.contains('expanded') && document.fullscreenElement === target) {
        await document.exitFullscreen();
      }
    } catch {
      // Keep the window-sized view when the browser denies full screen.
    }
  };
}
