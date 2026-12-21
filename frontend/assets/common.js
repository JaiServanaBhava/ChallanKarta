/* Shared auth (Officer & Citizen), Portable Server Base URL, IndexedDB sync, compression, GSAP, and 3D tilt helpers */
(() => {
  // Support pointing frontend to a separate backend server IP (e.g. http://192.168.x.x:8000) in the future
  const origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    const base = (localStorage.getItem('ck_server_url') || '').replace(/\/+$/, '');
    if (base && typeof input === 'string' && (input.startsWith('/api/') || input.startsWith('/uploads/'))) {
      return origFetch(base + input, init);
    }
    return origFetch(input, init);
  };
})();

window.ChallanKarta = (() => {
  function getDeviceFingerprint() {
    let fp = localStorage.getItem('ck_device_fp');
    if (!fp) {
      fp = 'ck-' + (crypto.randomUUID ? crypto.randomUUID().slice(0, 12) : Math.random().toString(36).slice(2, 14));
      localStorage.setItem('ck_device_fp', fp);
    }
    if (window.ChallanKartaIDB) window.ChallanKartaIDB.setKV('device_fp', fp);
    return fp;
  }

  function getAuthToken() {
    return localStorage.getItem('ck_token') || '';
  }

  function getAuthUser() {
    try {
      const raw = localStorage.getItem('ck_user');
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function saveAuth(token, user) {
    localStorage.setItem('ck_token', token);
    localStorage.setItem('ck_user', JSON.stringify(user));
    localStorage.removeItem('ck_citizen_token');
    localStorage.removeItem('ck_citizen');
    if (window.ChallanKartaIDB) {
      window.ChallanKartaIDB.setKV('active_session', { kind: 'OFFICER', token, user });
    }
  }

  function getCitizenToken() {
    return localStorage.getItem('ck_citizen_token') || '';
  }

  function getCitizenUser() {
    try {
      const raw = localStorage.getItem('ck_citizen');
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function saveCitizenAuth(token, citizen) {
    localStorage.setItem('ck_citizen_token', token);
    localStorage.setItem('ck_citizen', JSON.stringify(citizen));
    localStorage.removeItem('ck_token');
    localStorage.removeItem('ck_user');
    if (window.ChallanKartaIDB) {
      window.ChallanKartaIDB.setKV('active_session', { kind: 'CITIZEN', token, citizen });
    }
  }

  function logoutOfficer() {
    if (window.ChallanKartaV2V) {
      window.ChallanKartaV2V.stop();
    } else {
      const fp = localStorage.getItem('ck_device_fp');
      if (fp && navigator.sendBeacon) navigator.sendBeacon(`/api/proximity/beacon/${encodeURIComponent(fp)}`);
    }
    localStorage.removeItem('ck_token');
    localStorage.removeItem('ck_user');
    localStorage.removeItem('ck_citizen_token');
    localStorage.removeItem('ck_citizen');
    if (window.ChallanKartaIDB) window.ChallanKartaIDB.setKV('active_session', null);
    window.location.href = '/login';
  }

  async function authFetch(url, options = {}) {
    const token = getAuthToken();
    const headers = Object.assign({}, options.headers || {});
    if (token) headers['Authorization'] = `Bearer ${token}`;
    const res = await fetch(url, { ...options, headers });
    if (res.status === 401) {
      logoutOfficer();
      throw new Error('Authentication expired');
    }
    return res;
  }

  function getUploadAuthHeaders() {
    const token = getAuthToken() || getCitizenToken();
    return token ? { Authorization: `Bearer ${token}` } : {};
  }

  function isLoggedIn() {
    return Boolean(getAuthToken() || getCitizenToken());
  }

  function requireLoginRedirect(msg) {
    if (isLoggedIn()) {
      localStorage.removeItem('ck_token');
      localStorage.removeItem('ck_user');
      localStorage.removeItem('ck_citizen_token');
      localStorage.removeItem('ck_citizen');
    }
    if (msg) alert(msg);
    const next = encodeURIComponent(window.location.pathname || '/dashboard');
    window.location.href = `/login?next=${next}`;
    return false;
  }

  async function citizenFetch(url, options = {}) {
    const token = getCitizenToken();
    const headers = Object.assign({}, options.headers || {});
    if (token) headers['Authorization'] = `Bearer ${token}`;
    const res = await fetch(url, { ...options, headers });
    return res;
  }

  function prefersReducedMotion() {
    const osReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const userReduced = localStorage.getItem('ck_reduce_motion') === '1';
    return osReduced || userReduced;
  }

  function animateEntrance(selector) {
    if (typeof gsap === 'undefined' || prefersReducedMotion()) return;
    const els = document.querySelectorAll(selector);
    if (!els.length) return;
    gsap.from(els, {
      y: 20,
      opacity: 0,
      scale: 0.985,
      duration: 0.45,
      stagger: 0.05,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
    });
  }

  function animateCounter(el, target) {
    if (!el) return;
    const end = Number(target) || 0;
    if (typeof gsap === 'undefined' || prefersReducedMotion()) {
      el.textContent = String(end);
      return;
    }
    const obj = { val: 0 };
    gsap.to(obj, {
      val: end,
      duration: 0.7,
      ease: 'power2.out',
      onUpdate: () => {
        el.textContent = String(Math.round(obj.val));
      },
    });
  }

  function initCardTilt(selector = '.ck-tilt') {
    if (prefersReducedMotion() || window.matchMedia('(pointer: coarse)').matches) return;
    document.querySelectorAll(selector).forEach((card) => {
      if (card.dataset.tiltBound) return;
      card.dataset.tiltBound = '1';
      card.addEventListener('pointermove', (e) => {
        if (prefersReducedMotion()) return;
        const r = card.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - 0.5;
        const y = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform = `perspective(1000px) rotateX(${(-y * 3).toFixed(2)}deg) rotateY(${(x * 3).toFixed(2)}deg)`;
      });
      card.addEventListener('pointerleave', () => {
        card.style.transform = '';
      });
    });
  }

  let _imgWorker = null;
  let _imgWorkerSeq = 0;
  const _imgWorkerPending = new Map();

  function _getImageWorker() {
    if (_imgWorker !== null) return _imgWorker;
    if (typeof Worker === 'undefined' || typeof OffscreenCanvas === 'undefined' || typeof createImageBitmap === 'undefined') {
      _imgWorker = false;
      return false;
    }
    try {
      const code = `self.onmessage = async (e) => {
        const { id, file, maxDim, quality } = e.data;
        try {
          const bmp = await createImageBitmap(file);
          const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
          const w = Math.max(1, Math.round(bmp.width * scale));
          const h = Math.max(1, Math.round(bmp.height * scale));
          const canvas = new OffscreenCanvas(w, h);
          const ctx = canvas.getContext('2d');
          ctx.drawImage(bmp, 0, 0, w, h);
          bmp.close();
          const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality });
          self.postMessage({ id, blob });
        } catch (err) {
          self.postMessage({ id, error: true });
        }
      };`;
      const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
      _imgWorker = new Worker(url);
      _imgWorker.onmessage = (e) => {
        const { id, blob, error } = e.data || {};
        const cb = _imgWorkerPending.get(id);
        if (!cb) return;
        _imgWorkerPending.delete(id);
        cb(error ? null : blob);
      };
      _imgWorker.onerror = () => {
        _imgWorker = false;
      };
      return _imgWorker;
    } catch {
      _imgWorker = false;
      return false;
    }
  }

  // Fast raw metadata extractor (runs BEFORE any image compression so EXIF/XMP/C2PA/AI tags are never lost!)
  async function extractMetadataHint(file) {
    if (!file || !file.size) return '';
    try {
      const headSize = Math.min(file.size, 262144);
      const headBuf = await file.slice(0, headSize).arrayBuffer();
      const parts = [new TextDecoder('latin1').decode(headBuf)];
      if (file.size > headSize) {
        const tailSize = Math.min(file.size - headSize, 65536);
        const tailBuf = await file.slice(file.size - tailSize, file.size).arrayBuffer();
        parts.push(new TextDecoder('latin1').decode(tailBuf));
      }
      const rawText = parts.join('\n');
      // Pull readable ASCII runs likely containing EXIF/XMP/C2PA/Software/Prompt keys (keeps payload compact)
      const keywords = /chatgpt|openai|gpt-?4o|gpt-?image|dall|sora|gemini|imagen|synthid|c2pa|jumbf|trainedalgorithmicmedia|compositewithtrainedalgorithmicmedia|algorithmicmedia|midjourney|stable[\s_-]?diffusion|comfyui|automatic1111|firefly|generative|grok|copilot|meta\s*ai|ideogram|leonardo|recraft|canva|photoshop|lightroom|gimp|snapseed|picsart|remini|negative prompt|software|digital_source_type|made with ai|ai generated/i;
      const matches = rawText.match(/[\x20-\x7e]{5,240}/g) || [];
      const relevant = [];
      for (const m of matches) {
        if (keywords.test(m)) {
          relevant.push(m.trim());
          if (relevant.length >= 40) break;
        }
      }
      return relevant.join(' | ').slice(0, 6000);
    } catch {
      return '';
    }
  }

  function compressImageFile(file) {
    return new Promise((resolve) => {
      if (!file || !file.type.startsWith('image/')) {
        resolve(file);
        return;
      }
      // Preserve original bytes for images <= 4.5 MB so EXIF GPS, XMP, C2PA & AI metadata remain intact!
      if (file.size <= 4.5 * 1024 * 1024) {
        resolve(file);
        return;
      }
      const fallback = () => {
        if (typeof Compressor !== 'undefined') {
          new Compressor(file, {
            quality: 0.7,
            maxWidth: 1280,
            maxHeight: 1280,
            mimeType: 'image/jpeg',
            success(result) {
              resolve(new File([result], file.name.replace(/\.[^.]+$/, '.jpg'), { type: 'image/jpeg' }));
            },
            error() {
              resolve(file);
            },
          });
          return;
        }
        const img = new Image();
        const url = URL.createObjectURL(file);
        img.onload = () => {
          const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
          const canvas = document.createElement('canvas');
          canvas.width = Math.round(img.width * scale);
          canvas.height = Math.round(img.height * scale);
          canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
          canvas.toBlob(
            (blob) => {
              URL.revokeObjectURL(url);
              resolve(blob ? new File([blob], file.name.replace(/\.[^.]+$/, '.jpg'), { type: 'image/jpeg' }) : file);
            },
            'image/jpeg',
            0.7
          );
        };
        img.onerror = () => {
          URL.revokeObjectURL(url);
          resolve(file);
        };
        img.src = url;
      };

      const worker = _getImageWorker();
      if (worker) {
        const id = ++_imgWorkerSeq;
        _imgWorkerPending.set(id, (blob) => {
          if (blob) {
            resolve(new File([blob], file.name.replace(/\.[^.]+$/, '.jpg'), { type: 'image/jpeg' }));
          } else {
            fallback();
          }
        });
        worker.postMessage({ id, file, maxDim: 1280, quality: 0.7 });
        return;
      }
      fallback();
    });
  }

  function statusBadgeClass(status) {
    switch (status) {
      case 'Fast-track':
        return 'bg-emerald-500/20 text-emerald-200 border-emerald-400/50';
      case 'Verify':
        return 'bg-rose-500/20 text-rose-200 border-rose-400/50';
      case 'Review':
        return 'bg-amber-500/20 text-amber-200 border-amber-400/50';
      case 'APPROVED':
      case 'ISSUED':
        return 'bg-violet-500/25 text-violet-200 border-violet-400/50';
      case 'CONFIRMED':
        return 'bg-emerald-500/25 text-emerald-200 border-emerald-400/50';
      case 'UNDER REVIEW':
        return 'bg-fuchsia-500/25 text-fuchsia-200 border-fuchsia-400/50';
      case 'REJECTED':
      case 'REVOKED':
        return 'bg-slate-500/25 text-slate-200 border-slate-400/40';
      case 'AI_BLOCKED':
        return 'bg-rose-600/35 text-rose-100 border-rose-400';
      default:
        return 'bg-slate-500/20 text-slate-200 border-slate-400/40';
    }
  }

  return {
    getDeviceFingerprint,
    getAuthToken,
    getAuthUser,
    saveAuth,
    getCitizenToken,
    getCitizenUser,
    saveCitizenAuth,
    logoutOfficer,
    getUploadAuthHeaders,
    isLoggedIn,
    requireLoginRedirect,
    authFetch,
    citizenFetch,
    prefersReducedMotion,
    animateEntrance,
    animateCounter,
    initCardTilt,
    extractMetadataHint,
    compressImageFile,
    statusBadgeClass,
  };
})();
