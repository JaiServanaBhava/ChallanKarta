/* Powerful Burger Menu Sidebar (Dashboard First, User-Specific Tier & Rewards, Language, Theme, Accessibility — Zero Tech Jargon) */
(() => {
  function applySavedPrefs() {
    let theme = localStorage.getItem('ck_theme') || 'dark';
    if (theme !== 'light' && theme !== 'dark') theme = 'dark';
    document.documentElement.setAttribute('data-ck-theme', theme);

    const scale = localStorage.getItem('ck_font_scale') || '100';
    document.documentElement.setAttribute('data-font-scale', scale);

    document.documentElement.classList.toggle('ck-high-contrast', localStorage.getItem('ck_high_contrast') === '1');
    document.documentElement.classList.toggle('ck-reduce-motion', localStorage.getItem('ck_reduce_motion') === '1');
    document.documentElement.classList.toggle('ck_readable_spacing', false);
    document.documentElement.classList.toggle('ck-readable-spacing', localStorage.getItem('ck_readable_spacing') === '1');

    // Inject PWA Manifest + Service Worker so citizens & officers can install ChallanKarta as a native-like App
    if (document.head && !document.querySelector('link[rel="manifest"]')) {
      const m = document.createElement('link');
      m.rel = 'manifest';
      m.href = '/manifest.webmanifest';
      document.head.appendChild(m);
      const tc = document.createElement('meta');
      tc.name = 'theme-color';
      tc.content = '#170d33';
      document.head.appendChild(tc);
    }
    if ('serviceWorker' in navigator && !window.__ckSwReg) {
      window.__ckSwReg = true;
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    }
  }

  function formatIST() {
    try {
      const now = new Date();
      const datePart = new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata',
        weekday: 'short',
        day: '2-digit',
        month: 'short',
      }).format(now);
      const timePart = new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      }).format(now);
      return `${datePart} • ${timePart} IST`;
    } catch {
      return new Date().toLocaleString() + ' IST';
    }
  }

  function isActivePath(href) {
    const p = window.location.pathname || '/';
    if (href === '/dashboard') return p === '/' || p.startsWith('/dashboard') || p.startsWith('/capture');
    return p.startsWith(href);
  }

  async function mountNavAndA11y() {
    applySavedPrefs();
    if (document.getElementById('ck-nav-drawer')) return;

    // Silent background accelerator (zero visible technical jargon)
    if (window.ChallanKartaAccel) {
      window.ChallanKartaAccel.init().catch(() => {});
    }

    const announcer = document.createElement('div');
    announcer.id = 'ck-a11y-announcer';
    announcer.className = 'visually-hidden';
    announcer.setAttribute('aria-live', 'polite');
    announcer.setAttribute('aria-atomic', 'true');
    document.body.prepend(announcer);

    const announce = (msg) => {
      announcer.textContent = '';
      setTimeout(() => { announcer.textContent = msg; }, 30);
    };

    const mainEl = document.querySelector('main');
    if (mainEl && !mainEl.id) mainEl.id = 'main-content';
    if (mainEl && !document.querySelector('.skip-link')) {
      const skip = document.createElement('a');
      skip.href = `#${mainEl.id}`;
      skip.className = 'skip-link visually-hidden';
      skip.setAttribute('data-i18n', 'skip_main');
      skip.textContent = 'Skip to main content';
      document.body.prepend(skip);
    }

    // Large responsive Hamburger Button in top-left of <header>
    const openBtn = document.createElement('button');
    openBtn.type = 'button';
    openBtn.id = 'ck-drawer-open';
    openBtn.setAttribute('aria-label', 'Open dashboard menu, profile, language, theme, and accessibility');
    openBtn.setAttribute('aria-expanded', 'false');
    openBtn.setAttribute('aria-controls', 'ck-nav-drawer');
    openBtn.className = 'inline-flex items-center justify-center w-11 h-11 sm:w-12 sm:h-12 rounded-xl bg-gradient-to-br from-violet-600/55 to-emerald-500/40 hover:from-violet-500/75 hover:to-emerald-400/55 border border-violet-300/45 hover:border-emerald-300 text-white shrink-0 shadow-lg transition';
    openBtn.innerHTML = `
      <svg aria-hidden="true" viewBox="0 0 24 24" class="w-7 h-7" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round">
        <path d="M3.5 6.5h17M3.5 12h17M3.5 17.5h17"/>
      </svg>
    `;

    // Clean Live Civic Pill on right of <header>
    const rightStatus = document.createElement('div');
    rightStatus.className = 'flex items-center gap-2 text-[11px] font-bold shrink-0';
    rightStatus.innerHTML = `
      <span class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-200">
        <span class="w-2 h-2 rounded-full bg-emerald-400" aria-hidden="true"></span>
        <span>Live Portal</span>
      </span>
    `;

    const header = document.querySelector('header');
    if (header) {
      const innerRow = header.firstElementChild;
      if (innerRow) {
        const existingNav = innerRow.querySelector('nav');
        if (existingNav) existingNav.remove();

        const leftGroup = document.createElement('div');
        leftGroup.className = 'flex items-center gap-3 min-w-0';
        const firstChild = innerRow.firstElementChild;
        leftGroup.appendChild(openBtn);
        if (firstChild) leftGroup.appendChild(firstChild);
        innerRow.prepend(leftGroup);

        if (!document.getElementById('ck-officer-controls')) {
          innerRow.appendChild(rightStatus);
        }
      } else {
        header.prepend(openBtn);
      }
    }

    // Dashboard is FIRST option!
    const navItems = [
      { href: '/dashboard', key: 'nav_dashboard', label: 'Dashboard & Upload', desc: 'Main Workspace, Queue & Graphs', icon: 'M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z' },
      { href: '/citizen', key: 'nav_lookup', label: 'Check Challan', desc: 'Verify Notice, Inspector & Appeal', icon: 'M21 21l-5.2-5.2M11 18a7 7 0 100-14 7 7 0 000 14z' },
      { href: '/login', key: 'nav_login', label: 'Sign In / Switch User', desc: 'Citizen & District Officer Login', icon: 'M12 3l7 3v5c0 4.5-3 8.5-7 10-4-1.5-7-5.5-7-10V6l7-3z' },
      { href: '/vehicle', key: 'nav_vehicle', label: 'Vehicle Details & Sticker', desc: 'Live Cam, Upload OCR, Plate & MLA/MP Check', icon: 'M3 10h18v7H3v-7zm3 7a2 2 0 104 0m4 0a2 2 0 104 0M5 10l2-4h10l2 4' },
      { href: '/sos', key: 'nav_sos', label: '🚨 Emergency Police SOS', desc: 'Live Video + GPS Disaster / Accident Alert', icon: 'M12 2L2 19h20L12 2zm0 6v5m0 4h.01' },
      { href: '/petrofill', key: 'nav_petrofill', label: '⛽ PetroFill & Toll Help', desc: 'Scan Petrol Pumps, Tolls & Contact Numbers', icon: 'M4 20V6a2 2 0 012-2h6a2 2 0 012 2v14M14 10h2a2 2 0 012 2v5a2 2 0 002 2h0V8l-3-3' },
      { href: '/radar', key: 'nav_radar', label: '📡 V2V Collision Radar', desc: 'Live Multi-User Map & Proximity Beep Alert', icon: 'M12 12m-2 0a2 2 0 104 0a2 2 0 10-4 0M16.24 7.76a6 6 0 010 8.49M7.76 16.24a6 6 0 010-8.49M19.07 4.93a10 10 0 010 14.14M4.93 19.07a10 10 0 010-14.14' },
    ];

    const navLinksHtml = navItems
      .map((item) => {
        const active = isActivePath(item.href);
        return `
          <a href="${item.href}" title="${item.desc}" class="flex items-center justify-between gap-2.5 px-3 py-1.5 rounded-xl border transition ${
            active
              ? 'bg-gradient-to-r from-violet-600/45 to-emerald-500/35 border-emerald-400/70 text-white shadow'
              : 'bg-slate-950/65 hover:bg-violet-500/20 border-violet-400/25 text-slate-200'
          }">
            <div class="flex items-center gap-2.5 min-w-0">
              <span class="w-7 h-7 rounded-lg ${active ? 'bg-emerald-400 text-slate-950' : 'bg-violet-500/25 text-emerald-300'} grid place-items-center shrink-0">
                <svg aria-hidden="true" viewBox="0 0 24 24" class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="${item.icon}"/>
                </svg>
              </span>
              <span class="text-[13px] font-extrabold leading-tight truncate" data-i18n="${item.key}">${item.label}</span>
            </div>
            <span class="inline-flex items-center text-emerald-300 shrink-0">
              <svg aria-hidden="true" viewBox="0 0 20 20" class="w-3.5 h-3.5" fill="currentColor">
                <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.7-9.3a.75.75 0 00-1.06-1.06L9 11.28 7.36 9.64a.75.75 0 10-1.06 1.06l2.17 2.17a.75.75 0 001.06 0l4.17-4.17z" clip-rule="evenodd"/>
              </svg>
            </span>
          </a>
        `;
      })
      .join('');

    const drawer = document.createElement('dialog');
    drawer.id = 'ck-nav-drawer';
    drawer.className = 'ck-drawer text-slate-100';
    drawer.setAttribute('aria-label', 'Main menu, language, theme, and accessibility');
    drawer.innerHTML = `
      <div class="ck-drawer-scroller">
        <nav class="ck-drawer-sheet ck-scroll glass-gov-strong border-r border-emerald-400/40 p-3.5 justify-between gap-2.5">
          <div class="space-y-2.5">
            <div class="flex items-center justify-between gap-2 pb-2 border-b border-violet-400/25">
              <div class="flex items-center gap-2">
                <span class="w-8 h-8 rounded-xl bg-gradient-to-br from-violet-500 to-emerald-500 text-slate-950 grid place-items-center text-xs font-black shadow">CK</span>
                <div>
                  <div class="flex items-center gap-1.5">
                    <span class="text-sm font-extrabold text-white" data-i18n="brand_name">ChallanKarta</span>
                    <span class="inline-flex items-center px-1.5 py-0.5 rounded-full text-[9px] font-extrabold bg-emerald-500/25 border border-emerald-400/50 text-emerald-200">LIVE</span>
                  </div>
                  <time id="ck-ist-clock" aria-live="off" class="block text-[10px] font-mono text-emerald-300 tabular-nums"></time>
                </div>
              </div>
              <button type="button" id="ck-drawer-close" aria-label="Close menu" autofocus
                class="w-8 h-8 rounded-xl bg-slate-900/90 hover:bg-rose-500/25 border border-violet-400/35 text-white grid place-items-center text-sm font-bold">
                ✕
              </button>
            </div>

            <!-- Stylish ID-Only Pill (Shows ID or Guest — no name or medal) -->
            <div id="ck-drawer-user-card" class="px-3 py-2 rounded-xl bg-gradient-to-r from-slate-950/90 via-violet-950/60 to-slate-950/90 border border-emerald-400/40 flex items-center justify-between gap-2 shadow-inner">
              <span class="text-[10px] font-extrabold uppercase tracking-wider text-emerald-300">Active Session</span>
              <span id="ck-du-id" class="px-2.5 py-0.5 rounded-lg bg-emerald-500/15 border border-emerald-400/45 font-mono text-xs font-black text-white truncate max-w-[165px]">Guest</span>
            </div>

            <!-- Compact All-In-One Navigation Links (Fits without scrolling) -->
            <div class="space-y-1">
              ${navLinksHtml}
            </div>

            <!-- Compact Language & Light/Dark Theme Row -->
            <div class="grid grid-cols-2 gap-2 pt-0.5">
              <div>
                <label for="ck-lang-select" class="block text-[10px] font-bold uppercase tracking-wider text-emerald-300 mb-1">Language</label>
                <select id="ck-lang-select"
                  class="w-full px-2.5 py-1.5 rounded-xl bg-slate-950/90 border border-violet-400/40 text-slate-100 text-xs font-semibold cursor-pointer">
                  <option value="en">English</option>
                  <option value="te">తెలుగు</option>
                  <option value="hi">हिन्दी</option>
                </select>
              </div>
              <div class="ck-3d-dd">
                <span class="block text-[10px] font-bold uppercase tracking-wider text-emerald-300 mb-1">Theme</span>
                <button type="button" id="ck-theme-dd-btn"
                  class="ck-3d-dd-btn w-full px-2.5 py-1.5 rounded-xl bg-slate-950/90 border border-violet-400/40 text-xs font-extrabold text-slate-100 flex items-center justify-between gap-1">
                  <span id="ck-theme-dd-label" class="truncate">🌙 Dark</span>
                  <span class="text-emerald-300 text-xs">▾</span>
                </button>
                <div id="ck-theme-dd-panel" class="hidden ck-3d-dd-panel mt-1 rounded-xl bg-slate-950/95 border border-emerald-400/45 p-1 space-y-1">
                  <button type="button" data-ck-set-theme="dark"
                    class="ck-theme-opt ck-3d-dd-item w-full px-2.5 py-1.5 rounded-lg text-left text-[11px] font-bold flex items-center justify-between">
                    <span>🌙 Dark Mode</span><span class="ck-theme-tick text-emerald-300"></span>
                  </button>
                  <button type="button" data-ck-set-theme="light"
                    class="ck-theme-opt ck-3d-dd-item w-full px-2.5 py-1.5 rounded-lg text-left text-[11px] font-bold flex items-center justify-between">
                    <span>☀️ Light Mode</span><span class="ck-theme-tick text-emerald-300"></span>
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div class="pt-2 border-t border-violet-400/20 space-y-1.5">
            <button type="button" id="ck-drawer-install"
              class="w-full py-2 px-3 rounded-xl bg-gradient-to-r from-emerald-500/90 to-teal-500/90 hover:from-emerald-400 hover:to-teal-400 border border-emerald-300/60 text-slate-950 text-xs font-extrabold transition shadow">
              📲 Install ChallanKarta as App
            </button>
            <div class="grid grid-cols-2 gap-1.5">
              <button type="button" id="ck-drawer-a11y"
                class="py-1.5 px-2.5 rounded-xl bg-gradient-to-r from-violet-600/85 to-emerald-500/85 border border-emerald-400/50 text-white text-[11px] font-extrabold transition">
                ♿ A11y
              </button>
              <button type="button" id="ck-drawer-dev"
                class="py-1.5 px-2.5 rounded-xl bg-slate-950/85 hover:bg-violet-500/20 border border-violet-400/35 text-violet-200 text-[11px] font-extrabold transition">
                👨‍💻 Info
              </button>
            </div>
          </div>
        </nav>
      </div>
    `;

    // Accessibility Preferences Modal (<dialog>)
    const dlg = document.createElement('dialog');
    dlg.id = 'ck-a11y-dialog';
    dlg.setAttribute('aria-labelledby', 'ck-a11y-title');
    dlg.setAttribute('closedby', 'any');
    dlg.className = 'rounded-2xl p-0 bg-transparent max-w-md w-[92vw] text-slate-100 shadow-2xl';
    dlg.innerHTML = `
      <div class="glass-gov-strong rounded-2xl p-6 space-y-5 border border-emerald-400/40">
        <div class="flex items-center justify-between gap-3">
          <h1 id="ck-a11y-title" class="text-lg font-extrabold text-white">Accessibility &amp; Display</h1>
          <form method="dialog">
            <button type="submit" value="close" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-white" autofocus>Close</button>
          </form>
        </div>

        <div class="space-y-4 text-sm">
          <div>
            <span class="block text-xs font-bold uppercase tracking-wider text-emerald-300 mb-2">Text Size</span>
            <div class="grid grid-cols-4 gap-2">
              <button type="button" data-scale="90" class="ck-scale-btn py-2 rounded-xl bg-slate-900 border border-violet-400/30 font-bold text-xs">A-</button>
              <button type="button" data-scale="100" class="ck-scale-btn py-2 rounded-xl bg-slate-900 border border-violet-400/30 font-bold text-sm">A</button>
              <button type="button" data-scale="115" class="ck-scale-btn py-2 rounded-xl bg-slate-900 border border-violet-400/30 font-bold text-base">A+</button>
              <button type="button" data-scale="125" class="ck-scale-btn py-2 rounded-xl bg-slate-900 border border-violet-400/30 font-bold text-lg">A++</button>
            </div>
          </div>

          <div class="space-y-2.5">
            <label class="flex items-center justify-between p-3 rounded-xl bg-slate-900/75 border border-violet-400/25 cursor-pointer">
              <span class="font-semibold text-sm">High Contrast Mode</span>
              <input id="ck-opt-contrast" type="checkbox" class="w-5 h-5 accent-emerald-500">
            </label>
            <label class="flex items-center justify-between p-3 rounded-xl bg-slate-900/75 border border-violet-400/25 cursor-pointer">
              <span class="font-semibold text-sm">Reduce Motion &amp; 3D Effects</span>
              <input id="ck-opt-motion" type="checkbox" class="w-5 h-5 accent-emerald-500">
            </label>
            <label class="flex items-center justify-between p-3 rounded-xl bg-slate-900/75 border border-violet-400/25 cursor-pointer">
              <span class="font-semibold text-sm">Readable Text Spacing</span>
              <input id="ck-opt-spacing" type="checkbox" class="w-5 h-5 accent-emerald-500">
            </label>
          </div>

          <button type="button" id="ck-a11y-reset" class="w-full py-2.5 rounded-xl bg-violet-700/60 hover:bg-violet-600/70 text-xs font-bold text-white">
            Reset Accessibility Settings
          </button>
        </div>
      </div>
    `;

    // Developer & Portable Server Modal (<dialog>)
    const devDlg = document.createElement('dialog');
    devDlg.id = 'ck-dev-dialog';
    devDlg.setAttribute('aria-labelledby', 'ck-dev-title');
    devDlg.setAttribute('closedby', 'any');
    devDlg.className = 'rounded-2xl p-0 bg-transparent max-w-md w-[92vw] text-slate-100 shadow-2xl';
    devDlg.innerHTML = `
      <div class="glass-gov-strong rounded-2xl p-6 space-y-4 border border-violet-400/45">
        <div class="flex items-center justify-between gap-3">
          <h1 id="ck-dev-title" class="text-lg font-extrabold text-white">Developer Profile</h1>
          <form method="dialog">
            <button type="submit" value="close" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-white" autofocus>Close</button>
          </form>
        </div>

        <div class="p-4 rounded-xl bg-slate-950/80 border border-emerald-400/40 space-y-2 text-sm">
          <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-300">Created By</div>
          <div class="text-xl font-black text-white">Jai Servana Bhava</div>
          <div class="flex items-center justify-between pt-1 text-xs">
            <span class="text-slate-400">PIN / ID Number</span>
            <span class="px-2.5 py-1 rounded-lg bg-violet-600/35 border border-violet-400/45 font-mono font-extrabold text-emerald-200">26B25A4614</span>
          </div>
        </div>

        <div class="p-3.5 rounded-xl bg-slate-950/75 border border-violet-400/25 space-y-2 text-xs">
          <div class="font-bold text-violet-200">Portable Backend &amp; Public Cloudflare Links</div>
          <p class="text-[11px] text-slate-300">Connected Host: <code id="ck-dev-server-url" class="text-emerald-300"></code></p>
          <p class="text-[11px] text-slate-300">Cloudflare HTTPS: <a id="ck-dev-cf-url" href="#" target="_blank" rel="noopener" class="text-emerald-300 underline break-all">Checking...</a></p>
          <div class="flex gap-2">
            <input id="ck-server-input" type="url" placeholder="http://192.168.x.x:8000 (blank = current host)"
              class="flex-1 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-violet-400/35 text-white text-xs">
            <button type="button" id="ck-server-save" class="px-3 py-1.5 rounded-lg bg-emerald-500 text-slate-950 font-extrabold text-xs">Save</button>
          </div>
        </div>
      </div>
    `;

    document.body.appendChild(drawer);
    document.body.appendChild(dlg);
    document.body.appendChild(devDlg);

    // Populate stylish ID-only pill inside drawer (shows User ID or Guest — no name or medal)
    function refreshDrawerUserCard() {
      const idEl = document.getElementById('ck-du-id');
      if (!idEl) return;

      const officer = window.ChallanKarta?.getAuthUser();
      const citizen = window.ChallanKarta?.getCitizenUser();
      const citizenToken = window.ChallanKarta?.getCitizenToken();

      if (officer) {
        idEl.textContent = officer.user_uid || officer.badge_id || 'Officer';
        return;
      }

      if (citizen && citizen.user_uid) {
        idEl.textContent = citizen.user_uid;
        return;
      }

      if (citizenToken) {
        window.ChallanKarta.citizenFetch('/api/citizen/me')
          .then((r) => (r.ok ? r.json() : null))
          .then((data) => {
            if (data?.citizen?.user_uid) idEl.textContent = data.citizen.user_uid;
          })
          .catch(() => {});
        return;
      }

      idEl.textContent = 'Guest';
    }
    refreshDrawerUserCard();
    document.addEventListener('ck-user-updated', refreshDrawerUserCard);

    // Live IST Clock inside drawer
    const clockEl = document.getElementById('ck-ist-clock');
    const updateClock = () => { if (clockEl) clockEl.textContent = formatIST(); };
    updateClock();
    setInterval(updateClock, 1000);

    // Drawer Scroll-Snap + IntersectionObserver logic
    const closeBtn = document.getElementById('ck-drawer-close');
    const scroller = drawer.querySelector('.ck-drawer-scroller');
    const sheet = drawer.querySelector('.ck-drawer-sheet');

    async function openDrawer() {
      refreshDrawerUserCard();
      drawer.showModal();
      if (!CSS.supports('scroll-initial-target', 'nearest')) {
        scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'instant' });
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      }
      scroller.scrollTo({ left: 0, behavior: 'auto' });
    }

    function closeDrawer() {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'auto' });
    }

    if (!CSS.supports('animation-timeline: scroll()')) {
      scroller.addEventListener('scroll', () => {
        const ratio = Math.max(0, Math.min(1, 1 - scroller.scrollLeft / Math.max(1, sheet.offsetWidth)));
        drawer.style.setProperty('--drawer-backdrop', String(ratio));
      });
    }

    const visibleThreshold = 1 / Math.max(1, window.innerWidth);
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.at(-1);
        if (!entry) return;
        if (entry.intersectionRatio < visibleThreshold && drawer.open) {
          drawer.close();
          openBtn.setAttribute('aria-expanded', 'false');
        }
        if (entry.intersectionRatio === 1) {
          openBtn.setAttribute('aria-expanded', 'true');
        }
      },
      { root: drawer, threshold: [visibleThreshold, 1] }
    );
    observer.observe(sheet);

    openBtn.addEventListener('click', openDrawer);
    closeBtn.addEventListener('click', closeDrawer);
    drawer.addEventListener('click', (e) => { if (!sheet.contains(e.target)) closeDrawer(); });
    drawer.addEventListener('cancel', (e) => {
      if (e.cancelable) {
        e.preventDefault();
        closeDrawer();
      }
    });

    const langSel = document.getElementById('ck-lang-select');
    if (window.ChallanKartaI18n) {
      langSel.value = window.ChallanKartaI18n.getLang();
      window.ChallanKartaI18n.applyLanguage(langSel.value);
      langSel.addEventListener('change', () => {
        window.ChallanKartaI18n.applyLanguage(langSel.value);
        announce(`Language switched to ${langSel.options[langSel.selectedIndex].text}`);
      });
    }

    const themeDdBtn = document.getElementById('ck-theme-dd-btn');
    const themeDdPanel = document.getElementById('ck-theme-dd-panel');
    const themeDdLabel = document.getElementById('ck-theme-dd-label');

    function syncThemeButtons() {
      let current = localStorage.getItem('ck_theme') || 'dark';
      if (current !== 'light' && current !== 'dark') current = 'dark';
      themeDdLabel.textContent = current === 'light' ? '☀️ Light Mode (Daylight)' : '🌙 Dark Mode (Glass)';
      document.querySelectorAll('.ck-theme-opt').forEach((btn) => {
        const val = btn.getAttribute('data-ck-set-theme');
        const active = val === current;
        const tick = btn.querySelector('.ck-theme-tick');
        if (tick) tick.textContent = active ? '✓' : '';
        btn.className = active
          ? 'ck-theme-opt ck-3d-dd-item w-full px-3 py-2 rounded-lg text-left text-xs font-extrabold flex items-center justify-between bg-emerald-500/25 border border-emerald-400/60 text-emerald-100'
          : 'ck-theme-opt ck-3d-dd-item w-full px-3 py-2 rounded-lg text-left text-xs font-bold flex items-center justify-between text-slate-200 hover:bg-violet-500/20';
      });
    }
    syncThemeButtons();

    themeDdBtn.addEventListener('click', () => {
      themeDdPanel.classList.toggle('hidden');
    });

    document.querySelectorAll('.ck-theme-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.getAttribute('data-ck-set-theme');
        localStorage.setItem('ck_theme', next);
        document.documentElement.setAttribute('data-ck-theme', next);
        if (window.ChallanKarta3D) window.ChallanKarta3D.applyPalette(next);
        syncThemeButtons();
        themeDdPanel.classList.add('hidden');
        announce(`Theme changed to ${next} mode`);
      });
    });

    let deferredInstallPrompt = null;
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      deferredInstallPrompt = e;
    });

    document.getElementById('ck-drawer-install').addEventListener('click', async () => {
      if (deferredInstallPrompt) {
        deferredInstallPrompt.prompt();
        try { await deferredInstallPrompt.userChoice; } catch {}
        deferredInstallPrompt = null;
        return;
      }
      const isIos = /iphone|ipad|ipod/i.test(navigator.userAgent || '');
      alert(
        isIos
          ? 'To install ChallanKarta as an App on iPhone/iPad:\n1. Tap the Share button (↑) in Safari.\n2. Scroll down and tap "Add to Home Screen".'
          : 'To install ChallanKarta as a standalone App:\n• Chrome / Edge Mobile: Tap Menu (⋮) → "Install app" or "Add to Home screen".\n• Desktop Chrome / Edge: Click the Install icon in the right side of the address bar.'
      );
    });

    document.getElementById('ck-drawer-a11y').addEventListener('click', () => {
      drawer.close();
      openBtn.setAttribute('aria-expanded', 'false');
      dlg.showModal();
    });

    document.getElementById('ck-drawer-dev').addEventListener('click', () => {
      drawer.close();
      openBtn.setAttribute('aria-expanded', 'false');
      const curUrl = localStorage.getItem('ck_server_url') || window.location.origin;
      document.getElementById('ck-dev-server-url').textContent = curUrl;
      document.getElementById('ck-server-input').value = localStorage.getItem('ck_server_url') || '';
      const cfLinkEl = document.getElementById('ck-dev-cf-url');
      if (cfLinkEl) {
        cfLinkEl.textContent = 'Checking...';
        fetch('/api/server/info')
          .then((r) => (r.ok ? r.json() : null))
          .then((info) => {
            if (info?.cloudflare_url) {
              cfLinkEl.textContent = info.cloudflare_url;
              cfLinkEl.href = info.cloudflare_url;
            } else {
              cfLinkEl.textContent = info?.https_lan_url || curUrl;
              cfLinkEl.href = info?.https_lan_url || curUrl;
            }
          })
          .catch(() => { cfLinkEl.textContent = curUrl; });
      }
      devDlg.showModal();
    });

    document.getElementById('ck-server-save').addEventListener('click', () => {
      const val = document.getElementById('ck-server-input').value.trim().replace(/\/+$/, '');
      if (val) localStorage.setItem('ck_server_url', val);
      else localStorage.removeItem('ck_server_url');
      document.getElementById('ck-dev-server-url').textContent = val || window.location.origin;
      announce('Server endpoint updated');
    });

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      let outsideDown = false;
      const isOut = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      dlg.addEventListener('pointerdown', (e) => { outsideDown = isOut(e); });
      dlg.addEventListener('pointerup', (e) => { if (outsideDown && isOut(e)) dlg.close(); });
    }

    const optContrast = document.getElementById('ck-opt-contrast');
    const optMotion = document.getElementById('ck-opt-motion');
    const optSpacing = document.getElementById('ck-opt-spacing');

    optContrast.checked = localStorage.getItem('ck_high_contrast') === '1';
    optMotion.checked = localStorage.getItem('ck_reduce_motion') === '1';
    optSpacing.checked = localStorage.getItem('ck_readable_spacing') === '1';

    document.querySelectorAll('.ck-scale-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sc = btn.getAttribute('data-scale');
        localStorage.setItem('ck_font_scale', sc);
        applySavedPrefs();
        announce(`Text size set to ${sc}%`);
      });
    });

    optContrast.addEventListener('change', () => {
      localStorage.setItem('ck_high_contrast', optContrast.checked ? '1' : '0');
      applySavedPrefs();
      announce(optContrast.checked ? 'High contrast enabled' : 'High contrast disabled');
    });

    optMotion.addEventListener('change', () => {
      localStorage.setItem('ck_reduce_motion', optMotion.checked ? '1' : '0');
      applySavedPrefs();
      if (window.ChallanKarta3D) window.ChallanKarta3D.setPaused(optMotion.checked);
      announce(optMotion.checked ? 'Reduced motion enabled' : 'Motion enabled');
    });

    optSpacing.addEventListener('change', () => {
      localStorage.setItem('ck_readable_spacing', optSpacing.checked ? '1' : '0');
      applySavedPrefs();
      announce(optSpacing.checked ? 'Readable text spacing enabled' : 'Default text spacing');
    });

    document.getElementById('ck-a11y-reset').addEventListener('click', () => {
      localStorage.removeItem('ck_font_scale');
      localStorage.removeItem('ck_high_contrast');
      localStorage.removeItem('ck_reduce_motion');
      localStorage.removeItem('ck_readable_spacing');
      optContrast.checked = false;
      optMotion.checked = false;
      optSpacing.checked = false;
      applySavedPrefs();
      if (window.ChallanKarta3D) window.ChallanKarta3D.setPaused(false);
      announce('Accessibility settings reset');
    });

    if (window.ChallanKarta) {
      window.ChallanKarta.initCardTilt();
    }

    initGlobalV2VEngine();
  }

  function initGlobalV2VEngine() {
    if (window.ChallanKartaV2V) return;

    let worker = null;
    let watchId = null;
    let gpsPollId = null;
    let audioCtx = null;
    let lastBeepAt = 0;
    let lastLogAt = 0;
    let lastLoggedLevel = '';
    function readV2VLogs() {
      try {
        return JSON.parse(localStorage.getItem('ck_v2v_logs') || '[]');
      } catch {
        return [];
      }
    }
    function appendV2VLog(data) {
      if (!data || !data.should_beep) return;
      const nowMs = Date.now();
      if (data.alert_level === lastLoggedLevel && nowMs - lastLogAt < 6000) return;
      lastLoggedLevel = data.alert_level;
      lastLogAt = nowMs;
      const threatPeer = (data.threat_peers && data.threat_peers[0]) || (data.close_peers && data.close_peers[0]) || null;
      const entry = {
        id: `${nowMs}-${Math.random().toString(36).slice(2, 6)}`,
        time: new Date(nowMs).toLocaleTimeString('en-IN', { hour12: false }),
        level: data.alert_level,
        side: data.side_short || '',
        distance_m: data.threat_distance_m ?? data.nearest_distance_m,
        t_cpa_s: data.t_cpa_s,
        peer: threatPeer && threatPeer.label ? threatPeer.label : 'Cross-Traffic Vehicle',
        message: data.alert_message || '',
      };
      const logs = readV2VLogs();
      logs.unshift(entry);
      const trimmed = logs.slice(0, 60);
      try { localStorage.setItem('ck_v2v_logs', JSON.stringify(trimmed)); } catch {}
      lastState.logs = trimmed;
    }

    let lastState = {
      running: false,
      lat: null,
      lng: null,
      accuracy_m: null,
      speed_kmh: 0,
      heading_deg: 0,
      location_source: 'detecting',
      manual_pin: false,
      trail: [],
      others: [],
      close_peers: [],
      far_count: 0,
      active_count: 1,
      nearest_distance_m: null,
      alert_level: 'CLEAR',
      should_beep: false,
      threat_reason: 'NO_PEERS',
      side: 'CLEAR',
      side_short: '',
      is_cross_traffic: false,
      t_cpa_s: null,
      d_cpa_m: null,
      threat_distance_m: null,
      threat_peers: [],
      ui_status: 'Road clear — Silent',
      proximity_alert: false,
      collision_alert: false,
      caution_alert: false,
      crash_imminent: false,
      approaching: false,
      beep_interval_ms: 0,
      beep_count: 0,
      alert_message: '',
      threads: null,
      beep_stopped: false,
      logs: readV2VLogs(),
    };
    const listeners = new Set();

    function notifyAll() {
      listeners.forEach((fn) => {
        try { fn({ ...lastState }); } catch {}
      });
      renderGlobalBanner();
    }

    function ensureAudioContext(forceResume) {
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return null;
        if (!audioCtx) audioCtx = new Ctx();
        if (forceResume && audioCtx.state === 'suspended') {
          audioCtx.resume().catch(() => {});
        }
        return audioCtx;
      } catch {
        return null;
      }
    }

    function unlockAudioOnGesture() {
      const ctx = ensureAudioContext(true);
      if (ctx && ctx.state === 'running') {
        lastState.audio_locked = false;
      }
    }
    ['pointerdown', 'touchstart', 'click', 'keydown'].forEach((evt) => {
      document.addEventListener(evt, unlockAudioOnGesture, { passive: true });
    });

    function playEscalatingBeep(alertLevel, count, crashImminent) {
      const ctx = ensureAudioContext(true);
      if (!ctx) return;
      try {
        const now = ctx.currentTime;
        const comp = ctx.createDynamicsCompressor ? ctx.createDynamicsCompressor() : null;
        if (comp) {
          comp.threshold.setValueAtTime(-12, now);
          comp.ratio.setValueAtTime(8, now);
          comp.connect(ctx.destination);
        }
        const outNode = comp || ctx.destination;

        // Real multi-harmonic Blind-Spot Crash Siren ONLY for true intersecting collision threats
        if (crashImminent || alertLevel === 'CROSS_CRITICAL' || alertLevel === 'CRASH_WARNING' || alertLevel === 'CRITICAL') {
          [0, 0.21].forEach((offset) => {
            const oscA = ctx.createOscillator();
            const oscB = ctx.createOscillator();
            const sub = ctx.createOscillator();
            const g = ctx.createGain();
            oscA.type = 'sawtooth';
            oscB.type = 'square';
            sub.type = 'sawtooth';
            oscA.frequency.setValueAtTime(920, now + offset);
            oscA.frequency.linearRampToValueAtTime(1880, now + offset + 0.16);
            oscB.frequency.setValueAtTime(1380, now + offset);
            oscB.frequency.linearRampToValueAtTime(760, now + offset + 0.16);
            sub.frequency.setValueAtTime(220, now + offset);

            g.gain.setValueAtTime(0.95, now + offset);
            g.gain.exponentialRampToValueAtTime(0.02, now + offset + 0.18);
            oscA.connect(g);
            oscB.connect(g);
            sub.connect(g);
            g.connect(outNode);
            oscA.start(now + offset);
            oscB.start(now + offset);
            sub.start(now + offset);
            oscA.stop(now + offset + 0.19);
            oscB.stop(now + offset + 0.19);
            sub.stop(now + offset + 0.19);
          });
          if (navigator.vibrate) navigator.vibrate([400, 80, 400, 80, 400]);
          return;
        }

        const profiles = {
          CROSS_WARNING: { freqs: [1220, 1660], vol: 0.85, wave: 'sawtooth', gap: 0.15, dur: 0.13 },
          BLIND_SPOT_CAUTION: { freqs: [920, 1220], vol: 0.55, wave: 'triangle', gap: 0.18, dur: 0.13 },
          DANGER_CLOSE: { freqs: [1220, 1660, 1920], vol: 0.88, wave: 'sawtooth', gap: 0.14, dur: 0.13 },
          NEAR_ZONE: { freqs: [1080, 1440], vol: 0.78, wave: 'sawtooth', gap: 0.17, dur: 0.15 },
          ZONE_1KM: { freqs: [880, 1180], vol: 0.62, wave: 'triangle', gap: 0.20, dur: 0.15 },
        };
        const prof = profiles[alertLevel] || profiles.BLIND_SPOT_CAUTION;
        const total = Math.min(3, Math.max(1, count || prof.freqs.length));
        for (let i = 0; i < total; i++) {
          const offset = i * prof.gap;
          const osc = ctx.createOscillator();
          const harm = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = prof.wave;
          harm.type = 'square';
          osc.frequency.setValueAtTime(prof.freqs[i % prof.freqs.length], now + offset);
          harm.frequency.setValueAtTime(prof.freqs[i % prof.freqs.length] * 0.5, now + offset);
          gain.gain.setValueAtTime(prof.vol, now + offset);
          gain.gain.exponentialRampToValueAtTime(0.015, now + offset + prof.dur);
          osc.connect(gain);
          harm.connect(gain);
          gain.connect(outNode);
          osc.start(now + offset);
          harm.start(now + offset);
          osc.stop(now + offset + prof.dur + 0.01);
          harm.stop(now + offset + prof.dur + 0.01);
        }
        if (navigator.vibrate) {
          if (alertLevel === 'DANGER_CLOSE' || alertLevel === 'NEAR_ZONE') navigator.vibrate([220, 70, 220]);
          else navigator.vibrate([120]);
        }
      } catch {}
    }

    function maybeTriggerBeep(data) {
      // ONLY beep on a true cross-traffic / blind-spot / same-lane collision threat!
      if (!data || !data.should_beep) {
        lastState.beep_stopped = false;
        lastLoggedLevel = '';
        return;
      }
      appendV2VLog(data);
      if (lastState.beep_stopped) return;
      const interval = Math.max(480, Number(data.beep_interval_ms) || 1500);
      const nowMs = Date.now();
      if (nowMs - lastBeepAt >= interval) {
        lastBeepAt = nowMs;
        playEscalatingBeep(data.alert_level, data.beep_count, data.crash_imminent);
      }
    }

    function renderGlobalBanner() {
      let banner = document.getElementById('ck-v2v-banner');
      if (!lastState.should_beep || window.location.pathname.startsWith('/login')) {
        if (banner) banner.classList.add('hidden');
        return;
      }
      if (!banner) {
        banner = document.createElement('div');
        banner.id = 'ck-v2v-banner';
        banner.setAttribute('role', 'alert');
        banner.className = 'fixed bottom-3 right-3 left-3 sm:left-auto sm:max-w-md z-50 rounded-2xl p-3.5 border-2 shadow-2xl backdrop-blur-xl transition-all';
        document.body.appendChild(banner);
      }
      banner.classList.remove('hidden');
      const isCrit = lastState.crash_imminent || lastState.alert_level === 'CROSS_CRITICAL';
      const isWarn = lastState.alert_level === 'CROSS_WARNING';
      banner.style.background = isCrit
        ? 'rgba(127, 29, 29, 0.96)'
        : isWarn
          ? 'rgba(154, 52, 18, 0.96)'
          : 'rgba(120, 53, 15, 0.95)';
      banner.style.borderColor = isCrit ? '#fb7185' : isWarn ? '#fb923c' : '#fbbf24';

      const distText = (lastState.threat_distance_m ?? lastState.nearest_distance_m) != null
        ? `${lastState.threat_distance_m ?? lastState.nearest_distance_m} m`
        : '--';
      const sideBadge = lastState.side_short === 'LEFT'
        ? '← LEFT BLIND SPOT'
        : (lastState.side_short === 'RIGHT' ? 'RIGHT BLIND SPOT →' : (lastState.side_short || 'THREAT'));
      const ttcText = lastState.t_cpa_s != null ? `~${lastState.t_cpa_s}s` : '';

      banner.innerHTML = `
        <div class="flex items-start justify-between gap-2 text-white">
          <div class="min-w-0">
            <div class="flex flex-wrap items-center gap-1.5 text-[10px] font-black uppercase tracking-wider">
              <span class="px-2 py-0.5 rounded-full bg-white/20">${sideBadge}</span>
              ${ttcText ? `<span class="px-2 py-0.5 rounded-full bg-rose-500 text-white font-mono">${ttcText}</span>` : ''}
              <span class="font-mono text-amber-200">${distText}</span>
              <span class="${lastState.beep_stopped ? 'text-slate-300' : 'text-emerald-200'}">${lastState.beep_stopped ? '🔇 Stopped' : (isCrit ? '🚨 SIREN' : '🔊 Alert')}</span>
            </div>
            <div class="text-xs font-extrabold mt-1 leading-snug">${lastState.alert_message || 'Cross-traffic blind-spot alert!'}</div>
          </div>
          <a href="/radar" class="px-2.5 py-1.5 rounded-lg bg-white text-slate-950 text-[11px] font-black shrink-0">Radar →</a>
        </div>
        <div class="flex items-center gap-2 mt-2">
          <button type="button" id="ck-v2v-stop-btn"
            class="px-3 py-1.5 rounded-lg ${lastState.beep_stopped ? 'bg-emerald-400 text-slate-950' : 'bg-white text-rose-800'} text-xs font-black shadow">
            ${lastState.beep_stopped ? '🔊 Resume Siren' : '⏹ Stop Beep'}
          </button>
          <span class="text-[10px] text-white/80">Silent on parallel highway traffic</span>
        </div>
      `;

      const stopBtn = document.getElementById('ck-v2v-stop-btn');
      if (stopBtn) {
        stopBtn.onclick = () => {
          lastState.beep_stopped = !lastState.beep_stopped;
          if (!lastState.beep_stopped) {
            ensureAudioContext(true);
            playEscalatingBeep(lastState.alert_level, lastState.beep_count, lastState.crash_imminent);
          }
          notifyAll();
        };
      }
    }

    let lastGoodGnss = { lat: null, lng: null, accuracy_m: 9999, ts: 0 };
    let ipFallbackDone = false;

    function haversineM(lat1, lng1, lat2, lng2) {
      const R = 6371000;
      const dLat = ((lat2 - lat1) * Math.PI) / 180;
      const dLng = ((lng2 - lng1) * Math.PI) / 180;
      const a = Math.sin(dLat / 2) ** 2 + Math.cos((lat1 * Math.PI) / 180) * Math.cos((lat2 * Math.PI) / 180) * Math.sin(dLng / 2) ** 2;
      return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    }

    function bearingDeg(lat1, lng1, lat2, lng2) {
      const y = Math.sin(((lng2 - lng1) * Math.PI) / 180) * Math.cos((lat2 * Math.PI) / 180);
      const x = Math.cos((lat1 * Math.PI) / 180) * Math.sin((lat2 * Math.PI) / 180) -
        Math.sin((lat1 * Math.PI) / 180) * Math.cos((lat2 * Math.PI) / 180) * Math.cos(((lng2 - lng1) * Math.PI) / 180);
      return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
    }

    function pushLocation(lat, lng, accuracyM, speedKmh, headingDeg, sourceLabel) {
      if (lat == null || lng == null) return;
      const nLat = Number(lat);
      const nLng = Number(lng);
      const acc = accuracyM != null ? Math.round(Number(accuracyM)) : (lastState.accuracy_m || 25);
      const nowMs = Date.now();

      // If manual PC pin is locked, ignore coarse fallback overrides
      if (lastState.manual_pin && sourceLabel !== 'manual_pin') return;

      // Mobile GNSS Outlier Filter: ignore noisy >120m cell-tower jumps when crisp GNSS (<45m) was locked recently
      if (
        sourceLabel === 'gnss' &&
        acc > 120 &&
        lastGoodGnss.ts > 0 &&
        (nowMs - lastGoodGnss.ts) < 25000 &&
        lastGoodGnss.accuracy_m <= 45
      ) {
        return;
      }

      // Compute smooth real-time velocity & heading from consecutive fixes when browser speed is missing/null
      let compSpeed = speedKmh != null && speedKmh > 0 ? Number(speedKmh) : 0;
      let compHeading = headingDeg != null && headingDeg > 0 ? Number(headingDeg) : lastState.heading_deg;
      if (lastGoodGnss.lat != null && lastGoodGnss.ts > 0 && sourceLabel !== 'ip_geoip') {
        const dtS = (nowMs - lastGoodGnss.ts) / 1000;
        const distM = haversineM(lastGoodGnss.lat, lastGoodGnss.lng, nLat, nLng);
        if (dtS >= 0.7) {
          const minStep = acc <= 15 ? 1.4 : 3.0;
          if (distM >= minStep) {
            if (!compSpeed) compSpeed = (distM / dtS) * 3.6;
            compHeading = Math.round(bearingDeg(lastGoodGnss.lat, lastGoodGnss.lng, nLat, nLng));
          } else if (speedKmh == null) {
            compSpeed = 0;
          }
        }
      }

      if (sourceLabel === 'gnss' && acc <= 120) {
        lastGoodGnss = { lat: nLat, lng: nLng, accuracy_m: acc, ts: nowMs };
      }

      lastState.lat = nLat;
      lastState.lng = nLng;
      lastState.accuracy_m = acc;
      lastState.speed_kmh = Math.min(180, Math.round(compSpeed));
      lastState.heading_deg = Math.round(compHeading || 0);
      lastState.location_source = sourceLabel || 'gnss';

      const lastPt = lastState.trail[lastState.trail.length - 1];
      if (!lastPt || haversineM(lastPt.lat, lastPt.lng, nLat, nLng) >= 2.0) {
        lastState.trail = [...lastState.trail.slice(-34), { lat: nLat, lng: nLng, ts: nowMs }];
      }

      try {
        localStorage.setItem('ck_last_gps', JSON.stringify({
          lat: lastState.lat,
          lng: lastState.lng,
          accuracy_m: lastState.accuracy_m,
          manual: lastState.manual_pin,
          ts: nowMs,
        }));
      } catch {}
      if (worker) {
        worker.postMessage({
          type: 'LOCATION',
          lat: lastState.lat,
          lng: lastState.lng,
          accuracy_m: lastState.accuracy_m,
          speed_kmh: lastState.speed_kmh,
          heading_deg: lastState.heading_deg,
        });
      }
      notifyAll();
    }

    async function fetchPcIpFallback() {
      if (ipFallbackDone || lastState.lat != null) return;
      ipFallbackDone = true;
      try {
        const r = await fetch('/api/location/ip-hint');
        if (r.ok) {
          const d = await r.json();
          if (lastState.lat == null && d.lat != null && d.lng != null) {
            pushLocation(d.lat, d.lng, d.accuracy_m || 1500, 0, 0, d.source || 'ip_geoip');
          }
        }
      } catch {}
    }

    function startGpsWatchers() {
      if (!navigator.geolocation) {
        fetchPcIpFallback();
        return;
      }
      setTimeout(() => {
        if (lastState.lat == null) fetchPcIpFallback();
      }, 3200);

      if (watchId == null) {
        watchId = navigator.geolocation.watchPosition(
          (pos) => {
            pushLocation(
              pos.coords.latitude,
              pos.coords.longitude,
              pos.coords.accuracy,
              pos.coords.speed != null ? pos.coords.speed * 3.6 : null,
              pos.coords.heading || 0,
              'gnss'
            );
          },
          () => { fetchPcIpFallback(); },
          { enableHighAccuracy: true, maximumAge: 0, timeout: 12000 }
        );
      }
      if (!gpsPollId) {
        gpsPollId = setInterval(() => {
          if (lastState.manual_pin) return;
          navigator.geolocation.getCurrentPosition(
            (pos) => {
              pushLocation(
                pos.coords.latitude,
                pos.coords.longitude,
                pos.coords.accuracy,
                pos.coords.speed != null ? pos.coords.speed * 3.6 : null,
                pos.coords.heading || 0,
                'gnss'
              );
            },
            () => { fetchPcIpFallback(); },
            { enableHighAccuracy: true, maximumAge: 0, timeout: 9000 }
          );
        }, 4000);
      }
    }

    function start(opts = {}) {
      const ck = window.ChallanKarta;
      if (!ck) return;
      const loggedIn = ck.isLoggedIn();
      if (!loggedIn && !opts.allowGuest) return;

      const u = ck.getCitizenUser() || ck.getAuthUser();
      const devId = ck.getDeviceFingerprint();
      const label = u ? (u.name || u.username) : `Road User (${devId.slice(-4)})`;
      const userUid = u ? (u.user_uid || u.badge_id || '') : '';
      const apiBase = (localStorage.getItem('ck_server_url') || window.location.origin || '').replace(/\/+$/, '');

      if (!worker && typeof Worker !== 'undefined') {
        try {
          worker = new Worker('/assets/v2v_worker.js');
          worker.onmessage = (ev) => {
            const msg = ev.data || {};
            if (msg.type === 'PROXIMITY_UPDATE' && msg.data) {
              const d = msg.data;
              lastState = {
                ...lastState,
                running: true,
                others: d.others || [],
                close_peers: d.close_peers || [],
                threat_peers: d.threat_peers || [],
                far_count: d.far_count || 0,
                active_count: d.active_count || 1,
                nearest_distance_m: d.nearest_distance_m ?? null,
                threat_distance_m: d.threat_distance_m ?? null,
                alert_level: d.alert_level || 'CLEAR',
                should_beep: Boolean(d.should_beep),
                threat_reason: d.threat_reason || 'NO_PEERS',
                side: d.side || 'CLEAR',
                side_short: d.side_short || '',
                is_cross_traffic: Boolean(d.is_cross_traffic),
                t_cpa_s: d.t_cpa_s ?? null,
                d_cpa_m: d.d_cpa_m ?? null,
                ui_status: d.ui_status || 'Road clear — Silent',
                proximity_alert: Boolean(d.should_beep),
                collision_alert: Boolean(d.collision_alert),
                caution_alert: Boolean(d.caution_alert),
                crash_imminent: Boolean(d.crash_imminent),
                approaching: Boolean(d.approaching),
                beep_interval_ms: d.beep_interval_ms || 0,
                beep_count: d.beep_count || 0,
                alert_message: d.alert_message || '',
                threads: d.threads || null,
              };
              maybeTriggerBeep(lastState);
              notifyAll();
            }
          };
        } catch {
          worker = null;
        }
      }

      lastState.running = true;
      if (worker) {
        worker.postMessage({ type: 'CONFIG', apiBase, deviceId: devId, label, userUid });
      }

      try {
        const cached = JSON.parse(localStorage.getItem('ck_last_gps') || 'null');
        if (cached && cached.lat != null && cached.lng != null) {
          lastState.manual_pin = Boolean(cached.manual);
          pushLocation(cached.lat, cached.lng, cached.accuracy_m, 0, 0, cached.manual ? 'manual_pin' : 'cached');
        } else if (u && u.lat && u.lng) {
          pushLocation(u.lat, u.lng, 50, 0, 0, 'profile');
        } else if (opts.fallbackLat != null && opts.fallbackLng != null) {
          pushLocation(opts.fallbackLat, opts.fallbackLng, 1500, 0, 0, 'fallback');
        }
      } catch {}

      startGpsWatchers();
      try { navigator.wakeLock?.request?.('screen').catch(() => {}); } catch {}
    }

    function stop() {
      lastState.running = false;
      if (watchId != null && navigator.geolocation) {
        navigator.geolocation.clearWatch(watchId);
        watchId = null;
      }
      if (gpsPollId) {
        clearInterval(gpsPollId);
        gpsPollId = null;
      }
      if (worker) {
        worker.postMessage({ type: 'STOP' });
      }
      lastState.proximity_alert = false;
      notifyAll();
    }

    window.ChallanKartaV2V = {
      start,
      stop,
      setSim(enabled, offsetLat, offsetLng, meta) {
        if (worker) worker.postMessage({ type: 'SIM', enabled, offsetLat, offsetLng, meta });
      },
      stopBeep() {
        lastState.beep_stopped = true;
        notifyAll();
      },
      resumeBeep() {
        lastState.beep_stopped = false;
        ensureAudioContext(true);
        if (lastState.should_beep) playEscalatingBeep(lastState.alert_level, lastState.beep_count, lastState.crash_imminent);
        notifyAll();
      },
      clearLogs() {
        try { localStorage.removeItem('ck_v2v_logs'); } catch {}
        lastState.logs = [];
        lastLoggedLevel = '';
        notifyAll();
      },
      setManualPin(lat, lng) {
        lastState.manual_pin = true;
        pushLocation(lat, lng, 5, 0, 0, 'manual_pin');
      },
      resumeAutoGps() {
        lastState.manual_pin = false;
        ipFallbackDone = false;
        try {
          const cached = JSON.parse(localStorage.getItem('ck_last_gps') || 'null');
          if (cached) {
            cached.manual = false;
            localStorage.setItem('ck_last_gps', JSON.stringify(cached));
          }
        } catch {}
        if (navigator.geolocation) {
          navigator.geolocation.getCurrentPosition(
            (pos) => pushLocation(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, pos.coords.speed != null ? pos.coords.speed * 3.6 : 0, pos.coords.heading || 0, 'gnss'),
            () => fetchPcIpFallback(),
            { enableHighAccuracy: true, maximumAge: 0, timeout: 10000 }
          );
        }
        notifyAll();
      },
      getLogs() { return readV2VLogs(); },
      getState() { return { ...lastState }; },
      subscribe(fn) {
        listeners.add(fn);
        fn({ ...lastState });
        return () => listeners.delete(fn);
      },
    };

    // Start live GPS & Web Worker thread IMMEDIATELY on site open (every page: Guest, Citizen, or Officer)
    start({ allowGuest: true });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mountNavAndA11y);
  } else {
    mountNavAndA11y();
  }
})();
