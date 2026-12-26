// 自动换新版：页面开着时发了新版，自己换过去，不用人刷新。加一行就用：<script src="auto-refresh.js" defer></script>
// 认新版的办法：再取一次本页，比较里面引用的脚本、样式（带哈希或 ?v=）和 <meta name="build">。不用后端配合。
// 正在打字、有弹窗、有没保存的内容（页面可设 window.__busy = () => true）时先不换，闲下来再换。滚动位置留着。
(() => {
  const mark = d => [...d.querySelectorAll('script[src],link[rel~="stylesheet"][href],link[rel="modulepreload"][href],meta[name="build"]')]
    .map(e => e.getAttribute('src') || e.getAttribute('href') || e.content).filter(x => !/^(blob|data|chrome-extension):/.test(x));
  const key = 'auto-refresh:' + location.pathname;
  const y = sessionStorage.getItem(key);
  if (y !== null) { sessionStorage.removeItem(key); addEventListener('load', () => setTimeout(() => scrollTo(0, +y), 50)); }
  let base = null, ready = false, last = 0;
  const get = async () => {
    const r = await fetch(location.pathname + location.search, { cache: 'no-store', credentials: 'same-origin' });
    if (!r.ok || !/html/.test(r.headers.get('content-type') || '')) return null;
    return mark(new DOMParser().parseFromString(await r.text(), 'text/html')).join('\n');
  };
  const busy = () => {
    const a = document.activeElement;
    if (a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)) && (a.value || a.textContent)) return true;
    if ([...document.querySelectorAll('textarea,input:not([type]),input[type="text"],input[type="number"],input[type="search"]')].some(e => e.value && e.value !== e.defaultValue)) return true; // 填了一半、光标已移走
    if (document.querySelector('dialog[open],[role="dialog"]:not([hidden]),[aria-modal="true"]')) return true;
    return typeof window.__busy === 'function' && window.__busy();
  };
  const swap = () => { if (ready && !busy()) { sessionStorage.setItem(key, scrollY); location.reload(); } };
  const look = async () => {
    if (ready) return swap();
    if (Date.now() - last < 5000) return;
    last = Date.now();
    try {
      const now = await get();
      if (now === null) return;
      if (base === null) base = now; else if (now !== base) { ready = true; swap(); }
    } catch { /* 断网或服务正在重启，下次再看 */ }
  };
  look();
  addEventListener('focus', look);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) look(); });
  setInterval(() => { if (!document.hidden) look(); }, 60000);
})();
