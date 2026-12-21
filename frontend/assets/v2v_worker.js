/* Dedicated Browser Web Worker Thread for Smooth Flood-Guarded V2V Proximity & Location Beacons */
let cfg = {
  apiBase: '',
  deviceId: '',
  label: 'Road User',
  userUid: '',
};
let lastLoc = null;
let simEnabled = false;
let simOffset = { lat: 0.00018, lng: 0.00010 };
let simMeta = { label: 'Cross-Traffic Vehicle', speed_kmh: 48, heading_deg: 270, self_speed_kmh: null, self_heading_deg: null };
let timerId = null;
let busy = false;
let lastPostMs = 0;
let pendingTimer = null;

async function syncOnce(force = false) {
  if (!cfg.deviceId || !lastLoc || lastLoc.lat == null || lastLoc.lng == null) return;
  const now = Date.now();
  if (!force && now - lastPostMs < 850) {
    if (!pendingTimer) {
      pendingTimer = setTimeout(() => {
        pendingTimer = null;
        syncOnce(true);
      }, 900);
    }
    return;
  }
  if (busy) return;
  busy = true;
  lastPostMs = now;
  try {
    const base = cfg.apiBase || '';
    if (simEnabled) {
      await fetch(`${base}/api/proximity/beacon`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          device_id: 'sim-vehicle-demo',
          label: simMeta.label || 'Cross-Traffic Vehicle',
          lat: Number(lastLoc.lat) + Number(simOffset.lat),
          lng: Number(lastLoc.lng) + Number(simOffset.lng),
          speed_kmh: Number(simMeta.speed_kmh ?? 48),
          heading_deg: Number(simMeta.heading_deg ?? 0),
        }),
      }).catch(() => {});
    }

    const sendSpeed = (simEnabled && simMeta.self_speed_kmh != null) ? Number(simMeta.self_speed_kmh) : Number(lastLoc.speed_kmh || 0);
    const sendHeading = (simEnabled && simMeta.self_heading_deg != null) ? Number(simMeta.self_heading_deg) : Number(lastLoc.heading_deg || 0);

    const res = await fetch(`${base}/api/proximity/beacon`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        device_id: cfg.deviceId,
        label: cfg.label,
        user_uid: cfg.userUid || '',
        lat: Number(lastLoc.lat),
        lng: Number(lastLoc.lng),
        accuracy_m: lastLoc.accuracy_m != null ? Number(lastLoc.accuracy_m) : null,
        speed_kmh: sendSpeed,
        heading_deg: sendHeading,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      self.postMessage({ type: 'PROXIMITY_UPDATE', data });
    }
  } catch (err) {
    self.postMessage({ type: 'WORKER_ERR', message: String(err && err.message ? err.message : err) });
  } finally {
    busy = false;
  }
}

self.onmessage = (ev) => {
  const msg = ev.data || {};
  if (msg.type === 'CONFIG') {
    cfg = {
      apiBase: (msg.apiBase || '').replace(/\/+$/, ''),
      deviceId: msg.deviceId || cfg.deviceId,
      label: msg.label || cfg.label,
      userUid: msg.userUid || cfg.userUid,
    };
    if (!timerId) {
      timerId = setInterval(() => syncOnce(true), 2200);
    }
    syncOnce(false);
  } else if (msg.type === 'LOCATION') {
    lastLoc = {
      lat: msg.lat,
      lng: msg.lng,
      accuracy_m: msg.accuracy_m ?? null,
      speed_kmh: msg.speed_kmh || 0,
      heading_deg: msg.heading_deg || 0,
    };
    syncOnce(false);
  } else if (msg.type === 'SIM') {
    simEnabled = Boolean(msg.enabled);
    if (msg.offsetLat != null && msg.offsetLng != null) {
      simOffset = { lat: Number(msg.offsetLat), lng: Number(msg.offsetLng) };
    }
    if (msg.meta && typeof msg.meta === 'object') {
      simMeta = { ...simMeta, ...msg.meta };
    }
    if (!simEnabled && cfg.deviceId) {
      simMeta = { label: 'Cross-Traffic Vehicle', speed_kmh: 48, heading_deg: 270, self_speed_kmh: null, self_heading_deg: null };
      const base = cfg.apiBase || '';
      fetch(`${base}/api/proximity/beacon/sim-vehicle-demo`, { method: 'DELETE' }).catch(() => {});
    }
    syncOnce(true);
  } else if (msg.type === 'STOP') {
    if (timerId) {
      clearInterval(timerId);
      timerId = null;
    }
    if (pendingTimer) {
      clearTimeout(pendingTimer);
      pendingTimer = null;
    }
    if (cfg.deviceId) {
      const base = cfg.apiBase || '';
      fetch(`${base}/api/proximity/beacon/${encodeURIComponent(cfg.deviceId)}`, { method: 'DELETE' }).catch(() => {});
    }
    lastLoc = null;
  }
};
