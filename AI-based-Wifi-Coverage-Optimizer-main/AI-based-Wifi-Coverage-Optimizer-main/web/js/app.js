import { API_BASE_STORAGE_KEY, defaultApiBase, isStaleSavedApiBase, normalizeApiBase, resolveApiBase } from './api-config.js';

const $ = (id) => document.getElementById(id);
// Every API request (predict, optimize + stream, calibrate, site report) uses
// this one function, so there is a single place that decides the backend URL.
function getApiBase() {
    return normalizeApiBase($('apiBase')?.value) || defaultApiBase(window.location);
}
const canvas = $('editorCanvas');
const ctx = canvas.getContext('2d');
const wrap = $('canvasWrap');
const MATERIAL_COLORS = { drywall: '#b9c9df', brick: '#d6a077', concrete_rcc: '#a5b4c9', glass: '#67d9db', wood: '#c89a6d', metal_door: '#9aa8bd' };
const MATERIAL_LABELS = { drywall: 'Drywall / partition', brick: 'Brick', concrete_rcc: 'Concrete / RCC', glass: 'Glass', wood: 'Wood', metal_door: 'Metal door' };
const TOOL_LABELS = { select: 'Select and edit', wall: 'Draw walls · click to chain', room: 'Draw room rectangle', opening: 'Add a door or window', router: 'Place a router' };
const STORAGE_KEY = 'wifi_twin_editor_layout_v1';
let layout = blankLayout();
let tool = 'select';
let selected = new Set();
let undoStack = [],
    redoStack = [];
let gridVisible = true;
let gridStep = 0.25;
let camera = { scale: 42, ox: 55, oy: 500 };
let dpr = window.devicePixelRatio || 1;
let pendingWallStart = null;
let wallPreview = null;
let roomDrag = null;
let activeDrag = null;
let panDrag = null;
let spaceDown = false;
let toastTimer = null;
let clipboardItems = null;
let currentPanel = 'properties';
let imageElement = null;
let photoCalibrated = false;
let photoNatural = { width: 0, height: 0 };
let photoFit = null;
let calibration = { active: false, points: [], distanceM: 5 };
let pointerScreen = { x: 0, y: 0 };
let openMenuTarget = null;
let predictionData = null;
let predictionController = null;
let predictionTimer = null;
let dragPreviewTimer = null;
let predictionRequestId = 0;
let predictionLatencyMs = [];
let surveyClickMode = false;
let surveyMeasurements = [];
let snapshotA = null,
    snapshotB = null,
    compareSnapshots = false;
let optimizerGhosts = [];
let optimizerResult = null;
let optimizerController = null;
const HEATMAP_COLORS = ['#163b89', '#11bccc', '#f4df39', '#dc3037'];
const SERVER_COLORS = ['#448dff', '#f4a340', '#3bd6a0', '#d78cff', '#ff728e', '#57d0dc', '#b7d65b', '#ed8b53'];
const COVERAGE_COLORS = ['#252d3a', '#df5965', '#efad62', '#3db9ce', '#48ce91'];

function blankLayout() { return { schema_version: 1, units: 'm', layout_id: `layout-${Date.now().toString(36)}`, name: 'My floor plan', walls: [], routers: [], room_labels: [], metadata: { router_names: {} } }; }

function deepCopy(obj) { return JSON.parse(JSON.stringify(obj)); }

function uid(prefix = 'id') { return `${prefix}-${Math.random().toString(36).slice(2,7)}-${Date.now().toString(36).slice(-4)}`; }

function safeName(id) { return layout.metadata?.router_names?.[id] || id; }

function wallLength(w) { return Math.hypot(w.end.x - w.start.x, w.end.y - w.start.y); }

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

function toScreen(p) { return { x: camera.ox + p.x * camera.scale, y: camera.oy - p.y * camera.scale }; }

function toWorld(p) { return { x: (p.x - camera.ox) / camera.scale, y: (camera.oy - p.y) / camera.scale }; }

function clientPoint(e) { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }

function snapshot() { return deepCopy(layout); }

function persist() {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(layout));
        $('statusMessage').textContent = 'Saved locally';
    } catch (e) { $('statusMessage').textContent = 'Autosave unavailable (storage is full)'; }
}

function commit(before, message = 'Changes saved') {
    if (JSON.stringify(before) !== JSON.stringify(layout)) {
        undoStack.push(before);
        if (undoStack.length > 120) undoStack.shift();
        redoStack = [];
        persist();
        refreshUI();
        draw();
        if (message) showToast(message);
        schedulePrediction(false, 180);
    }
}

function edit(fn, message) {
    const before = snapshot();
    fn();
    commit(before, message);
}

function setTool(next) {
    tool = next;
    pendingWallStart = null;
    wallPreview = null;
    roomDrag = null;
    $('openingToolOptions').hidden = tool !== 'opening';
    document.querySelectorAll('[data-tool]').forEach(b => b.classList.toggle('active', b.dataset.tool === tool));
    canvas.dataset.tool = tool;
    $('modeLabel').textContent = TOOL_LABELS[tool] || tool;
    canvas.style.cursor = tool === 'select' ? 'default' : 'crosshair';
    draw();
}

function showToast(message, canvasToast = false) {
    const el = canvasToast ? $('canvasToast') : $('toast');
    el.textContent = message;
    el.classList.add(canvasToast ? 'show' : 'visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove(canvasToast ? 'show' : 'visible'), 2600);
}

function setStatus(message) { $('statusMessage').textContent = message; }

function titleCase(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

function allPoints() {
    const pts = [];
    layout.walls.forEach(w => pts.push(w.start, w.end));
    layout.routers.forEach(r => pts.push({ x: r.x, y: r.y }));
    layout.room_labels?.forEach(r => pts.push({ x: r.x, y: r.y }));
    return pts;
}

function fitView() {
    const pts = allPoints();
    let minX = 0,
        minY = 0,
        maxX = 12,
        maxY = 8;
    if (pts.length) {
        minX = Math.min(...pts.map(p => p.x)) - 0.8;
        minY = Math.min(...pts.map(p => p.y)) - 0.8;
        maxX = Math.max(...pts.map(p => p.x)) + 0.8;
        maxY = Math.max(...pts.map(p => p.y)) + 0.8;
    }
    const w = canvas.clientWidth || 800,
        h = canvas.clientHeight || 600;
    const spanX = Math.max(maxX - minX, 6),
        spanY = Math.max(maxY - minY, 5);
    camera.scale = Math.max(12, Math.min(85, (w - 90) / spanX, (h - 90) / spanY));
    camera.ox = (w - spanX * camera.scale) / 2 - minX * camera.scale;
    camera.oy = (h + spanY * camera.scale) / 2 + minY * camera.scale;
    updateZoomLabel();
    draw();
}

function setZoom(factor, anchor) {
    const at = anchor || { x: canvas.clientWidth / 2, y: canvas.clientHeight / 2 };
    const before = toWorld(at);
    camera.scale = clamp(camera.scale * factor, 10, 150);
    camera.ox = at.x - before.x * camera.scale;
    camera.oy = at.y + before.y * camera.scale;
    updateZoomLabel();
    draw();
}

function updateZoomLabel() { $('zoomLabel').textContent = `${Math.round(camera.scale/42*100)}%`; }

function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!camera.initialized) {
        camera.initialized = true;
        fitView();
    } else draw();
}

function updatePhotoFit() {
    if (!imageElement) return;
    const w = canvas.clientWidth,
        h = canvas.clientHeight;
    const s = Math.min((w - 60) / imageElement.naturalWidth, (h - 60) / imageElement.naturalHeight);
    photoFit = { scale: s, x: (w - imageElement.naturalWidth * s) / 2, y: (h - imageElement.naturalHeight * s) / 2 };
}

function loadBackground() {
    imageElement = null;
    const path = layout.background_image?.path;
    photoCalibrated = Boolean(layout.background_image?.scale?.distance_m > 0 && layout.background_image?.scale?.pixel_start && layout.background_image?.scale?.pixel_end);
    if (!path) return;
    const img = new Image();
    img.onload = () => {
        imageElement = img;
        photoNatural = { width: img.naturalWidth, height: img.naturalHeight };
        updatePhotoFit();
        draw();
    };
    img.onerror = () => showToast('Could not load the background image.');
    if (path.startsWith('data:') || /^(https?:|blob:|\/)/.test(path)) img.src = path;
    else img.src = `../${path.replace(/^\.\//,'')}`;
}

function currentCalibration() {
    const s = layout.background_image?.scale;
    if (!s || !Array.isArray(s.pixel_start) || !Array.isArray(s.pixel_end) || !Number(s.distance_m)) return null;
    const p0 = { x: s.pixel_start[0], y: s.pixel_start[1] },
        p1 = { x: s.pixel_end[0], y: s.pixel_end[1] };
    const len = dist(p0, p1);
    if (len < 1e-6 || s.distance_m <= 0) return null;
    return { p0, p1, len, angle: Math.atan2(p1.y - p0.y, p1.x - p0.x), distance: Number(s.distance_m) };
}

function drawBackground() {
    if (!imageElement) return;
    ctx.save();
    ctx.globalAlpha = .34;
    const cal = photoCalibrated ? currentCalibration() : null;
    if (cal) {
        const pxPerImagePixel = camera.scale * cal.distance / cal.len;
        ctx.translate(camera.ox, camera.oy);
        ctx.rotate(-cal.angle);
        ctx.scale(pxPerImagePixel, pxPerImagePixel);
        ctx.translate(-cal.p0.x, -cal.p0.y);
        ctx.drawImage(imageElement, 0, 0);
    } else { updatePhotoFit(); if (photoFit) { ctx.drawImage(imageElement, photoFit.x, photoFit.y, imageElement.naturalWidth * photoFit.scale, imageElement.naturalHeight * photoFit.scale); } }
    ctx.restore();
}

function drawGrid() {
    if (!gridVisible) return;
    const w = canvas.clientWidth,
        h = canvas.clientHeight;
    const worldTL = toWorld({ x: 0, y: 0 }),
        worldBR = toWorld({ x: w, y: h });
    const minX = Math.floor(Math.min(worldTL.x, worldBR.x) / gridStep) * gridStep;
    const maxX = Math.ceil(Math.max(worldTL.x, worldBR.x) / gridStep) * gridStep;
    const minY = Math.floor(Math.min(worldTL.y, worldBR.y) / gridStep) * gridStep;
    const maxY = Math.ceil(Math.max(worldTL.y, worldBR.y) / gridStep) * gridStep;
    ctx.lineWidth = 1;
    for (let x = minX; x <= maxX + 1e-4; x += gridStep) {
        const s = toScreen({ x, y: 0 }).x;
        const major = Math.abs(x - Math.round(x)) < 1e-5;
        ctx.strokeStyle = major ? '#24364f' : '#17273d';
        ctx.beginPath();
        ctx.moveTo(s, 0);
        ctx.lineTo(s, h);
        ctx.stroke();
    }
    for (let y = minY; y <= maxY + 1e-4; y += gridStep) {
        const s = toScreen({ x: 0, y }).y;
        const major = Math.abs(y - Math.round(y)) < 1e-5;
        ctx.strokeStyle = major ? '#24364f' : '#17273d';
        ctx.beginPath();
        ctx.moveTo(0, s);
        ctx.lineTo(w, s);
        ctx.stroke();
    }
    ctx.strokeStyle = '#365071';
    ctx.lineWidth = 1.2;
    const o = toScreen({ x: 0, y: 0 });
    ctx.beginPath();
    ctx.moveTo(o.x, 0);
    ctx.lineTo(o.x, h);
    ctx.moveTo(0, o.y);
    ctx.lineTo(w, o.y);
    ctx.stroke();
}

function renderWall(w) {
    const a = toScreen(w.start),
        b = toScreen(w.end),
        lw = Math.max(3, w.thickness_m * camera.scale);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = lw;
    ctx.strokeStyle = MATERIAL_COLORS[w.material] || MATERIAL_COLORS.drywall;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    for (let i = 0; i < (w.openings || []).length; i++) {
        const op = w.openings[i],
            len = wallLength(w);
        if (len < 1e-6) continue;
        const t0 = clamp(op.offset_m / len, 0, 1),
            t1 = clamp((op.offset_m + op.width_m) / len, 0, 1);
        const p0 = toScreen({ x: w.start.x + (w.end.x - w.start.x) * t0, y: w.start.y + (w.end.y - w.start.y) * t0 }),
            p1 = toScreen({ x: w.start.x + (w.end.x - w.start.x) * t1, y: w.start.y + (w.end.y - w.start.y) * t1 });
        ctx.lineWidth = Math.max(lw + 4, 7);
        ctx.strokeStyle = op.kind === 'doorway' ? '#0c1422' : op.kind === 'window' ? '#3dc7d0' : MATERIAL_COLORS[op.material || 'wood'];
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
        if (op.kind === 'window') {
            ctx.strokeStyle = '#b0ffff';
            ctx.lineWidth = 1.5;
            const dx = p1.x - p0.x,
                dy = p1.y - p0.y,
                mag = Math.hypot(dx, dy) || 1,
                nx = -dy / mag * 2.5,
                ny = dx / mag * 2.5;
            ctx.beginPath();
            ctx.moveTo(p0.x + nx, p0.y + ny);
            ctx.lineTo(p1.x + nx, p1.y + ny);
            ctx.moveTo(p0.x - nx, p0.y - ny);
            ctx.lineTo(p1.x - nx, p1.y - ny);
            ctx.stroke();
        } else if (op.kind === 'closed_door') {
            ctx.strokeStyle = '#f8ddb6';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p0.x + (p1.x - p0.x) * .94, p0.y + (p1.y - p0.y) * .94);
            ctx.stroke();
        }
    }
    const key = `wall:${w.id}`;
    if (selected.has(key)) {
        ctx.strokeStyle = '#65a8ff';
        ctx.lineWidth = Math.max(2, lw + 3);
        ctx.setLineDash([7, 4]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.setLineDash([]);
        for (const p of[a, b]) {
            ctx.fillStyle = '#ddebff';
            ctx.strokeStyle = '#367ee5';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
        }
    }
    if (tool === 'select' && selected.size === 1 && selected.has(key)) {
        ctx.fillStyle = '#fff';
        ctx.font = '11px system-ui';
        const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        const label = `${wallLength(w).toFixed(2)} m`;
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = '#12233b';
        roundedRect(ctx, mid.x - tw / 2 - 6, mid.y - 22, tw + 12, 18, 5, true, false);
        ctx.fillStyle = '#dbeaff';
        ctx.textAlign = 'center';
        ctx.fillText(label, mid.x, mid.y - 9);
    }
}

function roundedRect(c, x, y, w, h, r, fill, stroke) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.arcTo(x + w, y, x + w, y + h, r);
    c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r);
    c.arcTo(x, y, x + w, y, r);
    if (fill) c.fill();
    if (stroke) c.stroke();
}

function drawRouters() {
    layout.routers.forEach((r, i) => {
        const p = toScreen({ x: r.x, y: r.y }),
            sel = selected.has(`router:${r.id}`);
        ctx.save();
        ctx.fillStyle = sel ? '#24579a' : '#183d6d';
        ctx.strokeStyle = sel ? '#9bc7ff' : '#6ba6ff';
        ctx.lineWidth = sel ? 2.5 : 1.8;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.strokeStyle = '#b9d8ff';
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, Math.PI * 1.15, Math.PI * 1.85);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(p.x, p.y, 6.5, Math.PI * 1.15, Math.PI * 1.85);
        ctx.stroke();
        ctx.fillStyle = '#e6f2ff';
        ctx.beginPath();
        ctx.arc(p.x, p.y + 2.5, 1.4, 0, Math.PI * 2);
        ctx.fill();
        const label = safeName(r.id);
        ctx.font = '600 10px system-ui';
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = '#102038eF';
        roundedRect(ctx, p.x - tw / 2 - 7, p.y + 14, tw + 14, 18, 5, true, false);
        ctx.strokeStyle = '#294a71';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = '#bdd8fa';
        ctx.textAlign = 'center';
        ctx.fillText(label, p.x, p.y + 26);
        ctx.restore();
    });
}

function drawRoomLabels() {
    (layout.room_labels || []).forEach(room => {
        const p = toScreen(room);
        ctx.fillStyle = '#879ab6';
        ctx.font = '500 11px system-ui';
        ctx.textAlign = 'center';
        ctx.fillText(room.label, p.x, p.y);
    });
}

function drawPreview() {
    if (wallPreview) {
        const a = toScreen(wallPreview.start),
            b = toScreen(wallPreview.end);
        ctx.save();
        ctx.strokeStyle = '#75b2ff';
        ctx.lineWidth = Math.max(3, (Number($('defaultThickness').value) || .1) * camera.scale);
        ctx.setLineDash([7, 5]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#e5f2ff';
        ctx.font = '11px system-ui';
        ctx.textAlign = 'center';
        ctx.fillText(`${dist(wallPreview.start,wallPreview.end).toFixed(2)} m`, (a.x + b.x) / 2, (a.y + b.y) / 2 - 12);
        ctx.restore();
    } else if (tool === 'wall' && pendingWallStart && pointerScreen) {
        const p = snapPoint(toWorld(pointerScreen), pointerScreen);
        drawPreviewLine(pendingWallStart, p);
    }
    if (roomDrag) {
        const a = toScreen(roomDrag.start),
            b = toScreen(roomDrag.current);
        ctx.save();
        ctx.fillStyle = '#488cf01c';
        ctx.strokeStyle = '#77b4ff';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
        ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
        ctx.setLineDash([]);
        const p1 = roomDrag.start,
            p2 = roomDrag.current;
        ctx.fillStyle = '#deebff';
        ctx.font = '11px system-ui';
        ctx.textAlign = 'center';
        ctx.fillText(`${Math.abs(p2.x-p1.x).toFixed(2)} × ${Math.abs(p2.y-p1.y).toFixed(2)} m`, (a.x + b.x) / 2, Math.min(a.y, b.y) - 9);
        ctx.restore();
    }
}

function drawPreviewLine(start, end) {
    const a = toScreen(start),
        b = toScreen(end);
    ctx.save();
    ctx.strokeStyle = '#75b2ff';
    ctx.lineWidth = Math.max(3, (Number($('defaultThickness').value) || .1) * camera.scale);
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#e5f2ff';
    ctx.font = '11px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText(`${dist(start,end).toFixed(2)} m`, (a.x + b.x) / 2, (a.y + b.y) / 2 - 12);
    ctx.restore();
}

function drawScaleBar() {
    const w = canvas.clientWidth,
        h = canvas.clientHeight;
    const wanted = Math.min(5, Math.max(1, Math.floor((w - 150) / camera.scale)));
    const px = wanted * camera.scale;
    const x = w - 24 - px,
        y = h - 31;
    ctx.save();
    ctx.strokeStyle = '#a6b8d0';
    ctx.fillStyle = '#9fb1ca';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + px, y);
    ctx.moveTo(x, y - 5);
    ctx.lineTo(x, y + 4);
    ctx.moveTo(x + px, y - 5);
    ctx.lineTo(x + px, y + 4);
    ctx.stroke();
    ctx.font = '10px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText(`${wanted} m`, x + px / 2, y - 8);
    ctx.restore();
}

function halfToFloat(h) {
    const sign = (h & 0x8000) ? -1 : 1,
        exp = (h >> 10) & 0x1f,
        frac = h & 0x3ff;
    if (exp === 0) return sign * Math.pow(2, -14) * (frac / 1024);
    if (exp === 31) return frac ? NaN : sign * Infinity;
    return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function decodeGrid(encoded) {
    if (!encoded || encoded.encoding !== 'base64') throw new Error('The API returned a grid without base64 encoding.');
    const raw = atob(encoded.data),
        bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const count = encoded.shape.reduce((a, b) => a * b, 1);
    let values;
    if (encoded.dtype === 'float16') {
        const view = new DataView(bytes.buffer);
        values = new Float32Array(count);
        for (let i = 0; i < count; i++) values[i] = halfToFloat(view.getUint16(i * 2, true));
    } else if (encoded.dtype === 'uint8') { values = bytes; } else if (encoded.dtype === 'int16') {
        const view = new DataView(bytes.buffer);
        values = new Int16Array(count);
        for (let i = 0; i < count; i++) values[i] = view.getInt16(i * 2, true);
    } else throw new Error(`Unsupported grid type ${encoded.dtype}`);
    return { rows: encoded.shape[0], cols: encoded.shape[1], values };
}

function normalizePrediction(response) {
    const g = response.grid,
        l = response.layers;
    const decoded = {};
    for (const key of['best_server_rssi_dbm', 'sinr_db', 'throughput_mbps', 'coverage_class', 'assignment_index', 'best_server_index', 'calibration_uncertainty_db'])
        if (l[key]) decoded[key] = decodeGrid(l[key]);
        else if (key === 'best_server_index' && l.assignment_index) decoded[key] = decodeGrid(l.assignment_index);
    return { response, grid: g, metrics: response.metrics || {}, routerIds: response.router_ids || [], rssi: decoded.best_server_rssi_dbm, sinr: decoded.sinr_db, throughput: decoded.throughput_mbps, coverage: decoded.coverage_class, confidence: decoded.calibration_uncertainty_db ? {...decoded.calibration_uncertainty_db, values: decoded.calibration_uncertainty_db.values.map(v => Math.max(0, 100 - v * 10)) } : null, assignment: decoded.assignment_index, bestServer: decoded.best_server_index, receivedAt: Date.now() };
}

function clonePrediction(data) { if (!data) return null; const copyLayer = x => x ? { rows: x.rows, cols: x.cols, values: x.values.slice() } : null; return {...data, rssi: copyLayer(data.rssi), sinr: copyLayer(data.sinr), throughput: copyLayer(data.throughput), coverage: copyLayer(data.coverage), assignment: copyLayer(data.assignment), bestServer: copyLayer(data.bestServer), routerIds: [...data.routerIds], metrics: {...data.metrics } }; }

function queueDragPreview() {
    if (dragPreviewTimer !== null) return;
    dragPreviewTimer = setTimeout(() => {
        dragPreviewTimer = null;
        schedulePrediction(true, 0);
    }, 180);
}

function schedulePrediction(lowResolution = false, delay = 160) {
    clearTimeout(predictionTimer);
    if (predictionController) {
        predictionController.abort();
        predictionController = null;
    }
    const requestId = ++predictionRequestId;
    if (layout.walls.length === 0 || layout.routers.length === 0) {
        predictionData = null;
        $('predictionStatus').textContent = 'WAITING';
        $('predictionStatus').className = 'selection-chip';
        $('probeStatus').textContent = 'Add at least one wall and one router.';
        $('captureABtn').disabled = $('captureBBtn').disabled = $('exportHeatmapPngBtn').disabled = true;
        $('compareToggleBtn').disabled = true;
        draw();
        return;
    }
    $('predictionStatus').textContent = 'QUEUED';
    $('predictionStatus').className = 'selection-chip prediction-running';
    predictionTimer = setTimeout(() => runPrediction(lowResolution, requestId), Math.max(0, delay));
}
async function runPrediction(lowResolution, requestId) {
    if (requestId !== predictionRequestId) return;
    const controller = new AbortController();
    predictionController = controller;
    const start = performance.now();
    $('predictionStatus').textContent = lowResolution ? 'PREVIEW…' : 'PREDICTING…';
    $('predictionStatus').className = 'selection-chip prediction-running';
    // Read only: saving here used to pin an old localhost URL forever.
    const apiBase = getApiBase();
    try {
        const payload = { layout: deepCopy(layout), engine: $('predictionEngine').value, cell_size_m: lowResolution ? 0.75 : 0.25, include_png: false };
        const response = await fetch(`${apiBase}/api/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: controller.signal });
        const body = await response.json();
        if (!response.ok) throw new Error(body.message || body.error || `HTTP ${response.status}`);
        const parsed = normalizePrediction(body);
        const elapsed = performance.now() - start;
        if (requestId !== predictionRequestId) return;
        predictionData = parsed;
        predictionLatencyMs.push(Number(elapsed.toFixed(2)));
        if (predictionLatencyMs.length > 80) predictionLatencyMs.shift();
        updatePredictionStats(parsed, elapsed);
        draw();
        updateHoverProbe(pointerScreen);
        $('predictionStatus').textContent = `${body.engine_used||body.engine_requested} · ${elapsed.toFixed(0)} ms`;
        $('predictionStatus').className = 'selection-chip prediction-ready';
        $('captureABtn').disabled = $('captureBBtn').disabled = $('exportHeatmapPngBtn').disabled = false;
        $('compareToggleBtn').disabled = !(snapshotA && snapshotB);
        $('statusMessage').textContent = `WiFi ${lowResolution?'preview':'prediction'} ready · ${elapsed.toFixed(1)} ms · cache ${body.cache||'—'}`;
        window.dispatchEvent(new CustomEvent('wifitwin:prediction', { detail: { latency_ms: elapsed, low_resolution: lowResolution, cache: body.cache, engine_used: body.engine_used, grid: body.grid } }));
    } catch (err) {
        if (err.name === 'AbortError') return;
        if (requestId !== predictionRequestId) return;
        $('predictionStatus').textContent = 'API ERROR';
        $('predictionStatus').className = 'selection-chip prediction-error';
        $('statusMessage').textContent = `Prediction failed: ${err.message}`;
        $('probeStatus').textContent = `API request failed: ${err.message}`;
        showToast(`WiFi prediction failed: ${err.message}`);
    } finally { if (requestId === predictionRequestId) predictionController = null; }
}

function updatePredictionStats(data, elapsed) {
    const m = data.metrics || {};
    $('wifiCoverage').textContent = Number.isFinite(m.coverage_percentage) ? `${m.coverage_percentage.toFixed(1)}%` : '—';
    $('wifiDeadArea').textContent = Number.isFinite(m.dead_area_m2) ? `${m.dead_area_m2.toFixed(1)} m²` : '—';
    $('wifiP5').textContent = Number.isFinite(m.p5_throughput_mbps) ? `${m.p5_throughput_mbps.toFixed(1)} Mbps` : '—';
    $('wifiHealth').textContent = Number.isFinite(m.health_score) ? `${m.health_score.toFixed(0)} / 100` : '—';
    renderHeatmapLegend(data);
}

function blendColor(t) {
    const stops = [{ t: 0, c: [17, 31, 117] }, { t: .34, c: [0, 202, 223] }, { t: .67, c: [245, 224, 54] }, { t: 1, c: [220, 37, 43] }];
    t = clamp(t, 0, 1);
    let a = stops[0],
        b = stops[stops.length - 1];
    for (let i = 0; i < stops.length - 1; i++)
        if (t >= stops[i].t && t <= stops[i + 1].t) {
            a = stops[i];
            b = stops[i + 1];
            break;
        }
    const u = (t - a.t) / (b.t - a.t || 1);
    return `rgb(${a.c.map((v,i)=>Math.round(v+(b.c[i]-v)*u)).join(',')})`;
}

function heatColor(value, mode, data) { if (!Number.isFinite(value)) return 'rgba(0,0,0,0)'; if (mode === 'signal') return blendColor((value + 70) / 50); if (mode === 'sinr') return blendColor(value / 40); if (mode === 'throughput') return blendColor(value / 100); if (mode === 'coverage') return COVERAGE_COLORS[clamp(Math.round(value), 0, 4)]; if (mode === 'confidence') return blendColor(value / 100); if (mode === 'best-server') { const n = Math.round(value); return n < 0 ? '#303744' : SERVER_COLORS[n % SERVER_COLORS.length]; } return blendColor((value + 95) / 60); }

function selectedLayer(data, mode) { return mode === 'signal' ? data.rssi : mode === 'best-server' ? data.bestServer : mode === 'sinr' ? data.sinr : mode === 'throughput' ? data.throughput : mode === 'confidence' ? data.confidence : data.coverage; }

function drawHeatmapData(data, mode, xMin = 0, xMax = canvas.clientWidth) {
    if (!data || !data.grid) return;
    const layer = selectedLayer(data, mode),
        rssi = data.rssi;
    if (!layer) return;
    const cell = data.grid.cell_size_m,
        px = Math.max(1, cell * camera.scale),
        opacity = (Number($('heatmapOpacity')?.value ?? 68) / 100),
        highlightDead = Boolean($('deadZoneToggle')?.checked && rssi);
    ctx.save();
    ctx.beginPath();
    ctx.rect(xMin, 0, Math.max(0, xMax - xMin), canvas.clientHeight);
    ctx.clip();
    ctx.globalAlpha = opacity;
    for (let row = 0; row < layer.rows; row++) {
        const worldY = data.grid.y_min_center_m + row * cell,
            sy = toScreen({ x: 0, y: worldY }).y;
        for (let col = 0; col < layer.cols; col++) {
            const worldX = data.grid.x_min_center_m + col * cell,
                sx = toScreen({ x: worldX, y: 0 }).x;
            if (sx + px / 2 < xMin || sx - px / 2 > xMax || sy + px / 2 < 0 || sy - px / 2 > canvas.clientHeight) continue;
            const v = layer.values[row * layer.cols + col];
            ctx.fillStyle = heatColor(v, mode, data);
            ctx.fillRect(sx - px / 2 - .25, sy - px / 2 - .25, px + .5, px + .5);
            if (highlightDead && rssi.values[row * rssi.cols + col] < -82) {
                ctx.fillStyle = 'rgba(235,49,70,.43)';
                ctx.fillRect(sx - px / 2, sy - px / 2, px, px);
                if (px > 6) {
                    ctx.strokeStyle = 'rgba(255,190,196,.30)';
                    ctx.lineWidth = .6;
                    ctx.beginPath();
                    ctx.moveTo(sx - px / 2, sy + px / 2);
                    ctx.lineTo(sx + px / 2, sy - px / 2);
                    ctx.stroke();
                }
            }
        }
    }
    ctx.restore();
}

function drawContours(data, xMin = 0, xMax = canvas.clientWidth) {
    if (!data?.rssi || !$('contourToggle')?.checked) return;
    const layer = data.rssi,
        g = data.grid,
        cell = g.cell_size_m,
        levels = [
            [-67, '#61f0ab'],
            [-75, '#ffd26a'],
            [-82, '#ff707b']
        ];
    ctx.save();
    ctx.beginPath();
    ctx.rect(xMin, 0, Math.max(0, xMax - xMin), canvas.clientHeight);
    ctx.clip();
    ctx.lineWidth = 1.6;
    ctx.globalAlpha = .95;
    for (const [level, color] of levels) {
        ctx.strokeStyle = color;
        ctx.beginPath();
        for (let row = 0; row < layer.rows - 1; row++) {
            for (let col = 0; col < layer.cols - 1; col++) {
                const vals = [layer.values[row * layer.cols + col], layer.values[row * layer.cols + col + 1], layer.values[(row + 1) * layer.cols + col + 1], layer.values[(row + 1) * layer.cols + col]];
                if (vals.some(v => !Number.isFinite(v))) continue;
                const wx = g.x_min_center_m + col * cell,
                    wy = g.y_min_center_m + row * cell;
                const pts = [{ x: wx, y: wy }, { x: wx + cell, y: wy }, { x: wx + cell, y: wy + cell }, { x: wx, y: wy + cell }];
                const crossings = [];
                for (let e = 0; e < 4; e++) {
                    const j = (e + 1) % 4,
                        v0 = vals[e],
                        v1 = vals[j];
                    if ((v0 < level && v1 >= level) || (v1 < level && v0 >= level)) {
                        const t = (level - v0) / (v1 - v0 || 1);
                        crossings.push({ x: pts[e].x + (pts[j].x - pts[e].x) * t, y: pts[e].y + (pts[j].y - pts[e].y) * t });
                    }
                }
                if (crossings.length >= 2) {
                    for (let k = 0; k + 1 < crossings.length; k += 2) {
                        const a = toScreen(crossings[k]),
                            b = toScreen(crossings[k + 1]);
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                    }
                }
            }
        }
        ctx.stroke();
    }
    ctx.restore();
}

function drawHeatmapOverlay() {
    if (!predictionData) return;
    const mode = $('heatmapMode')?.value || 'signal';
    if (compareSnapshots && snapshotA && snapshotB) {
        const mid = canvas.clientWidth / 2;
        drawHeatmapData(snapshotA, mode, 0, mid);
        drawHeatmapData(snapshotB, mode, mid, canvas.clientWidth);
        drawContours(snapshotA, 0, mid);
        drawContours(snapshotB, mid, canvas.clientWidth);
        ctx.save();
        ctx.strokeStyle = '#f3f7ff';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(mid, 0);
        ctx.lineTo(mid, canvas.clientHeight);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '700 12px system-ui';
        ctx.fillStyle = '#fff';
        ctx.textAlign = 'left';
        ctx.fillText('A · snapshot', 12, 22);
        ctx.fillText('B · snapshot', mid + 12, 22);
        ctx.restore();
    } else {
        drawHeatmapData(predictionData, mode);
        drawContours(predictionData);
    }
}

function renderHeatmapLegend(data = predictionData) {
    const el = $('heatmapLegend');
    if (!el) return;
    el.replaceChildren();
    const mode = $('heatmapMode')?.value || 'signal';
    if (mode === 'best-server') {
        const ids = data?.routerIds || [];
        ids.forEach((id, i) => {
            const row = document.createElement('div');
            row.className = 'legend-key';
            const sw = document.createElement('i');
            sw.className = 'legend-swatch';
            sw.style.background = SERVER_COLORS[i % SERVER_COLORS.length];
            const text = document.createElement('span');
            text.textContent = `${i+1}. ${layout.metadata?.router_names?.[id] || id}`;
            row.append(sw, text);
            el.append(row);
        });
        const row = document.createElement('div');
        row.className = 'legend-key';
        const sw = document.createElement('i');
        sw.className = 'legend-swatch';
        sw.style.background = '#303744';
        row.append(sw, document.createTextNode('Unassociated'));
        el.append(row);
        return;
    }
    if (mode === 'coverage') {
        ['Dead', 'Poor', 'Fair', 'Good', 'Excellent'].forEach((label, i) => {
            const row = document.createElement('div');
            row.className = 'legend-key';
            const sw = document.createElement('i');
            sw.className = 'legend-swatch';
            sw.style.background = COVERAGE_COLORS[i];
            row.append(sw, document.createTextNode(label));
            el.append(row);
        });
        return;
    }
    const grad = document.createElement('div');
    grad.className = 'legend-gradient';
    el.append(grad);
    const scale = document.createElement('div');
    scale.className = 'legend-scale';
    let labels = mode === 'signal' ? ['−70 dBm', '−55', '−40', '−20 dBm'] : mode === 'sinr' ? ['0 dB', '10', '20', '40 dB'] : ['0 Mbps', '25', '50', '100 Mbps'];
    labels.forEach(t => {
        const span = document.createElement('span');
        span.textContent = t;
        scale.append(span);
    });
    el.append(scale);
    const weak = document.createElement('div');
    weak.className = 'legend-key';
    const sw = document.createElement('i');
    sw.className = 'legend-swatch';
    sw.style.background = '#e9364e';
    weak.append(sw, document.createTextNode('Weak / dead zone (< −82 dBm)'));
    el.append(weak);
}

function updateHoverProbe(screen) {
    const data = (compareSnapshots && snapshotA && snapshotB) ? (screen.x < canvas.clientWidth / 2 ? snapshotA : snapshotB) : predictionData;
    if (!data?.rssi || !data.grid) return;
    const world = toWorld(screen),
        g = data.grid,
        cell = g.cell_size_m,
        col = Math.round((world.x - g.x_min_center_m) / cell),
        row = Math.round((world.y - g.y_min_center_m) / cell);
    if (row < 0 || col < 0 || row >= data.rssi.rows || col >= data.rssi.cols) { $('probeStatus').textContent = 'Pointer is outside the predicted grid.'; return; }
    const i = row * data.rssi.cols + col,
        r = data.rssi.values[i],
        s = data.sinr?.values[i],
        t = data.throughput?.values[i],
        c = data.coverage?.values[i],
        idx = data.bestServer?.values[i] ?? data.assignment?.values[i] ?? -1;
    $('probeStatus').textContent = `${compareSnapshots?'Snapshot '+(screen.x<canvas.clientWidth/2?'A':'B')+' · ':''}Cell ${col+1}, ${row+1} · ${g.cell_size_m.toFixed(2)} m`;
    $('probeRssi').textContent = Number.isFinite(r) ? `${r.toFixed(1)} dBm` : '—';
    $('probeSinr').textContent = Number.isFinite(s) ? `${s.toFixed(1)} dB` : '—';
    $('probeMbps').textContent = Number.isFinite(t) ? `${t.toFixed(1)} Mbps` : '—';
    $('probeServer').textContent = `Best server: ${idx>=0?(layout.metadata?.router_names?.[data.routerIds[idx]]||data.routerIds[idx]||`Router ${idx+1}`):'None'} · ${['Dead','Poor','Fair','Good','Excellent'][clamp(Math.round(c||0),0,4)]}`;}
function captureSnapshot(which){if(!predictionData){showToast('Run a prediction first.');return;}if(which==='A')snapshotA=clonePrediction(predictionData);else snapshotB=clonePrediction(predictionData);compareSnapshots=false;$('compareToggleBtn').textContent='Compare A / B';$('compareToggleBtn').disabled=!(snapshotA&&snapshotB);$('snapshotState').textContent=`A: ${snapshotA?'captured':'empty'} · B: ${snapshotB?'captured':'empty'}`;draw();showToast(`Snapshot ${which} captured.`);}
function toggleCompare(){if(!(snapshotA&&snapshotB))return;compareSnapshots=!compareSnapshots;$('compareToggleBtn').textContent=compareSnapshots?'Exit compare':'Compare A / B';$('snapshotState').textContent=compareSnapshots?'Split view: A on left · B on right':'Snapshots captured · compare is off';draw();}
function clearSnapshots(){snapshotA=snapshotB=null;compareSnapshots=false;$('compareToggleBtn').disabled=true;$('compareToggleBtn').textContent='Compare A / B';$('snapshotState').textContent='Capture two predictions to compare side by side.';draw();}
async function exportSiteReport(){
  if(!layout.walls.length||!layout.routers.length){showToast('Add at least one wall and one router before exporting a site report.');return;}
  const button=$('exportSiteReportBtn');button.disabled=true;button.textContent='Generating site report…';
  const apiBase=getApiBase();
  try{
    const response=await fetch(`${apiBase}/api/site-report`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({layout:deepCopy(layout),engine:$('predictionEngine')?.value||'physics',cell_size_m:0.5})});
    if(!response.ok){let detail={};try{detail=await response.json();}catch{}throw new Error(detail.message||detail.error||`HTTP ${response.status}`);}
    const blob=await response.blob();if(blob.type!=='application/pdf'&&blob.size<8)throw new Error('The server did not return a PDF report.');
    const url=URL.createObjectURL(blob),anchor=document.createElement('a');anchor.href=url;anchor.download=`wifi_site_report_${(layout.layout_id||'layout').replace(/[^a-z0-9_-]/gi,'_')}.pdf`;document.body.append(anchor);anchor.click();anchor.remove();setTimeout(()=>URL.revokeObjectURL(url),1500);showToast('WiFi site report downloaded.');
  }catch(err){showToast(`Could not generate site report: ${err.message}. Ensure run.bat is running and the API address is correct.`);}
  finally{button.disabled=false;button.textContent='Export WiFi site report (PDF)';}
}
function exportHeatmapPng(){if(!predictionData){showToast('Run a prediction before exporting.');return;}draw();canvas.toBlob(blob=>{if(!blob){showToast('Could not create PNG export.');return;}const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`wifi_twin_${$('heatmapMode').value}_${new Date().toISOString().replace(/[:.]/g,'-')}.png`;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);showToast('Heatmap PNG exported.');},'image/png');}

function drawOptimizerGhosts(){if(!optimizerGhosts.length)return;ctx.save();ctx.lineWidth=2;ctx.setLineDash([6,4]);optimizerGhosts.forEach((r,i)=>{const p=toScreen({x:r.x,y:r.y});ctx.strokeStyle='#5ff1dc';ctx.fillStyle='rgba(30,190,177,.13)';ctx.beginPath();ctx.arc(p.x,p.y,15,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.setLineDash([]);ctx.strokeStyle='#a1fff2';ctx.lineWidth=1.7;ctx.beginPath();ctx.moveTo(p.x-8,p.y);ctx.lineTo(p.x+8,p.y);ctx.moveTo(p.x,p.y-8);ctx.lineTo(p.x,p.y+8);ctx.stroke();ctx.setLineDash([6,4]);const label=`GHOST ${i+1}`;ctx.font='700 10px system-ui';const tw=ctx.measureText(label).width;ctx.fillStyle='rgba(4,24,36,.93)';roundedRect(ctx,p.x-tw/2-5,p.y-31,tw+10,15,4,true,false);ctx.fillStyle='#84fff0';ctx.textAlign='center';ctx.fillText(label,p.x,p.y-20);});ctx.restore();}
function shouldShowEmptyState(){return !calibration.active && layout.walls.length===0;}
function draw(){if(!canvas.clientWidth||!canvas.clientHeight)return;const w=canvas.clientWidth,h=canvas.clientHeight;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);drawBackground();drawGrid();drawHeatmapOverlay();layout.walls.forEach(renderWall);drawRoomLabels();drawRouters();drawOptimizerGhosts();drawPreview();drawScaleBar();$('emptyState').hidden=!shouldShowEmptyState();}
function snapPoint(p,screen,shift=false,ignoreWallId=null){let q={x:p.x,y:p.y};if(shift&&pendingWallStart){const dx=Math.abs(q.x-pendingWallStart.x),dy=Math.abs(q.y-pendingWallStart.y);if(dx>=dy)q.y=pendingWallStart.y;else q.x=pendingWallStart.x;}const snapDist=10/camera.scale;let candidate=null,best=snapDist;for(const w of layout.walls){if(w.id===ignoreWallId)continue;for(const pt of [w.start,w.end]){const d=dist(q,pt);if(d<best){best=d;candidate={x:pt.x,y:pt.y};}}}if(candidate)q=candidate;else{const gx=Math.round(q.x/gridStep)*gridStep,gy=Math.round(q.y/gridStep)*gridStep;if(dist(q,{x:gx,y:gy})<Math.max(.08,12/camera.scale))q={x:gx,y:gy};}
  // Axis snapping helps line up new endpoints with existing endpoints in either coordinate.
  const axisThreshold=9/camera.scale;let bestX=null,bestY=null,dxBest=axisThreshold,dyBest=axisThreshold;for(const w of layout.walls){for(const pt of [w.start,w.end]){const dx=Math.abs(q.x-pt.x),dy=Math.abs(q.y-pt.y);if(dx<dxBest){dxBest=dx;bestX=pt.x;}if(dy<dyBest){dyBest=dy;bestY=pt.y;}}}if(bestX!==null)q.x=bestX;if(bestY!==null)q.y=bestY;return {x:Math.round(q.x*1000)/1000,y:Math.round(q.y*1000)/1000};}
function segmentProjection(p,a,b){const dx=b.x-a.x,dy=b.y-a.y,len2=dx*dx+dy*dy;if(len2<1e-12)return {t:0,point:a,d:dist(p,a)};const t=clamp(((p.x-a.x)*dx+(p.y-a.y)*dy)/len2,0,1);const point={x:a.x+t*dx,y:a.y+t*dy};return {t,point,d:dist(p,point)};}
function hitTest(screen){
  // Small interactive handles take priority over the wall strokes they sit on.
  for(const r of layout.routers){const p=toScreen(r),d=dist(screen,p);if(d<14)return {type:'router',id:r.id};}
  let endpointHit=null,endpointDistance=12;
  for(const w of layout.walls){if(!selected.has(`wall:${w.id}`))continue;for(const [endpoint,p] of [['start',toScreen(w.start)],['end',toScreen(w.end)]]){const d=dist(screen,p);if(d<endpointDistance){endpointDistance=d;endpointHit={type:'endpoint',wallId:w.id,endpoint};}}}
  if(endpointHit)return endpointHit;
  let openingHit=null,openingDistance=12;
  for(const w of layout.walls){const len=wallLength(w);for(let i=0;i<(w.openings||[]).length;i++){const op=w.openings[i],t=(op.offset_m+op.width_m/2)/(len||1),p=toScreen({x:w.start.x+(w.end.x-w.start.x)*t,y:w.start.y+(w.end.y-w.start.y)*t}),d=dist(screen,p);if(d<openingDistance){openingDistance=d;openingHit={type:'opening',wallId:w.id,index:i};}}}
  if(openingHit)return openingHit;
  let wallHit=null,wallDistance=Infinity;
  for(const w of layout.walls){const a=toScreen(w.start),b=toScreen(w.end),pr=segmentProjection(screen,a,b),threshold=Math.max(8,w.thickness_m*camera.scale/2+4);if(pr.d<threshold&&pr.d<wallDistance){wallDistance=pr.d;wallHit={type:'wall',id:w.id};}}
  return wallHit;
}
function targetKey(target){if(!target)return null;if(target.type==='wall'||target.type==='router')return `${target.type}:${target.id}`;if(target.type==='opening')return `opening:${target.wallId}:${target.index}`;if(target.type==='endpoint')return `wall:${target.wallId}`;return null;}
function selectedWallIds(){return [...selected].filter(k=>k.startsWith('wall:')).map(k=>k.slice(5));}
function selectedRouterIds(){return [...selected].filter(k=>k.startsWith('router:')).map(k=>k.slice(7));}
function selectedOpening(){const key=[...selected].find(k=>k.startsWith('opening:'));if(!key)return null;const [,wallId,index]=key.split(':');return {wallId,index:Number(index)};}
function targetSelected(target){const key=targetKey(target);if(!key)return; if(selected.has(key)){if(!target.type==='endpoint')return;}else if(!window.event?.shiftKey)selected.clear();selected.add(key);}
function selectTarget(target,shift){if(!target){if(!shift)selected.clear();refreshUI();draw();return;}const key=targetKey(target);if(!key)return;if(shift){if(selected.has(key))selected.delete(key);else selected.add(key);}else if(!selected.has(key)){selected.clear();selected.add(key);}refreshUI();draw();}
function newWall(start,end){const thickness=clamp(Number($('defaultThickness').value)||.1,.03,1);return {id:uid('wall'),start:{x:start.x,y:start.y},end:{x:end.x,y:end.y},thickness_m:thickness,material:$('defaultMaterial').value||'drywall'};}
function addWall(start,end){if(dist(start,end)<.12){showToast('Wall is too short.');return;}edit(()=>{layout.walls.push(newWall(start,end));},'Wall added');}
function addRoom(a,b){const x1=Math.min(a.x,b.x),x2=Math.max(a.x,b.x),y1=Math.min(a.y,b.y),y2=Math.max(a.y,b.y);if(x2-x1<.5||y2-y1<.5){showToast('Room must be at least 0.5 m × 0.5 m.');return;}edit(()=>{const corners=[{x:x1,y:y1},{x:x2,y:y1},{x:x2,y:y2},{x:x1,y:y2}];for(let i=0;i<4;i++){const start=corners[i],end=corners[(i+1)%4];const exists=layout.walls.some(w=>(dist(w.start,start)<0.02&&dist(w.end,end)<0.02)||(dist(w.start,end)<0.02&&dist(w.end,start)<0.02));if(!exists)layout.walls.push(newWall(start,end));}layout.room_labels=layout.room_labels||[];layout.room_labels.push({label:`Room ${layout.room_labels.length+1}`,x:x1+(x2-x1)*0.25,y:(y1+y2)/2});},'Room added · shared edges reused');}
function createRouter(p){const band=Number($('routerBand').value)||2.4;const id=uid('router');const router={id,x:Math.round(p.x*100)/100,y:Math.round(p.y*100)/100,tx_power_dbm:Number($('routerPower').value)||18,band_ghz:band,channel:Number($('routerChannel').value)||(band===2.4?1:36),antenna_gain_dbi:Number($('routerGain').value)||3};edit(()=>{layout.routers.push(router);layout.metadata=layout.metadata||{};layout.metadata.router_names=layout.metadata.router_names||{};layout.metadata.router_names[id]=`Router ${layout.routers.length}`;},'Router placed');selected.clear();selected.add(`router:${id}`);refreshUI();}
function addOpening(wall,kind){const len=wallLength(wall),width=kind==='window'?1.2:kind==='closed_door' ? 0.85 : 0.9;if(len<width+.05){showToast('This wall is too short for that opening.');return;}const opening={kind,offset_m:Math.max(0,(len-width)/2),width_m:width};if(kind==='closed_door')opening.material='wood';if(kind==='window')opening.material='glass';edit(()=>{wall.openings=wall.openings||[];wall.openings.push(opening);},`${titleCase(kind.replace('_',' '))} added`);selected.clear();selected.add(`opening:${wall.id}:${wall.openings.length-1}`);refreshUI();}
function normalizeLayout(raw){if(!raw||typeof raw!=='object')throw new Error('JSON root must be an object.');if(raw.schema_version!==1||raw.units!=='m')throw new Error('Expected layout schema version 1 with units "m".');if(!Array.isArray(raw.walls)||!Array.isArray(raw.routers))throw new Error('Layout must contain walls and routers arrays.');for(const [i,w] of raw.walls.entries()){if(!w.start||!w.end||![w.start.x,w.start.y,w.end.x,w.end.y,w.thickness_m].every(Number.isFinite)||w.thickness_m<=0)throw new Error(`Wall ${i+1} has invalid coordinates or thickness.`);if(!MATERIAL_COLORS[w.material])throw new Error(`Wall ${i+1} has unsupported material ${w.material}.`);w.openings=w.openings||[];for(const op of w.openings){if(!['doorway','closed_door','window'].includes(op.kind)||!(op.width_m>0)||op.offset_m<0||op.offset_m+op.width_m>wallLength(w)+.001)throw new Error(`Wall ${w.id} has an invalid opening.`);}}
 for(const [i,r] of raw.routers.entries()){if(![r.x,r.y,r.tx_power_dbm,r.band_ghz,r.channel,r.antenna_gain_dbi].every(Number.isFinite)||![2.4,5].includes(r.band_ghz))throw new Error(`Router ${i+1} has invalid properties.`);}raw.room_labels=raw.room_labels||[];raw.metadata=raw.metadata||{};raw.metadata.router_names=raw.metadata.router_names||{};raw.layout_id=raw.layout_id||uid('layout');raw.name=raw.name||'Imported floor plan';return raw;}
function validateForExport(){const errors=[];if(layout.walls.length<1)errors.push('Add at least one wall.');if(layout.routers.length<1)errors.push('Place at least one router.');layout.walls.forEach((w,i)=>{if(wallLength(w)<.01)errors.push(`Wall ${i+1} has zero length.`);(w.openings||[]).forEach((o,j)=>{if(o.offset_m<0||o.width_m<=0||o.offset_m+o.width_m>wallLength(w)+.001)errors.push(`Opening ${j+1} on wall ${w.id} is out of bounds.`);});});return errors;}
function exportLayout(){const errors=validateForExport();if(errors.length){showToast(`Cannot export yet: ${errors.join(' ')}`);return;}const blob=new Blob([JSON.stringify(layout,null,2)+'\n'],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`${(layout.name||'wifi_twin_layout').trim().replace(/[^a-z0-9-_]+/gi,'_')}.json`;document.body.append(a);a.click();a.remove();URL.revokeObjectURL(url);showToast('Layout JSON exported.');}
function importLayoutObject(raw){const normalized=normalizeLayout(deepCopy(raw));const before=snapshot();layout=normalized;selected.clear();undoStack.push(before);redoStack=[];if(imageElement)imageElement=null;loadBackground();persist();fitView();refreshUI();showToast('Layout imported successfully.');schedulePrediction(false,100);}
function updateOpeningsForWall(w){const len=wallLength(w);w.openings=(w.openings||[]).map(o=>({...o,offset_m:clamp(o.offset_m,0,Math.max(0,len-o.width_m))})).filter(o=>len>0&&o.width_m<=len);}
function translateSelection(base,dx,dy){layout=deepCopy(base);for(const key of selected){if(key.startsWith('wall:')){const id=key.slice(5),w=layout.walls.find(w=>w.id===id);if(w){w.start.x+=dx;w.start.y+=dy;w.end.x+=dx;w.end.y+=dy;}}else if(key.startsWith('router:')){const id=key.slice(7),r=layout.routers.find(r=>r.id===id);if(r){r.x+=dx;r.y+=dy;}}else if(key.startsWith('opening:')){const [,wid,idx]=key.split(':');const w=layout.walls.find(w=>w.id===wid),op=w?.openings?.[Number(idx)];if(w&&op){const len=wallLength(w);if(len>0)op.offset_m=clamp(op.offset_m+(dx*(w.end.x-w.start.x)+dy*(w.end.y-w.start.y))/len,0,Math.max(0,len-op.width_m));}}}}
function moveEndpoint(base,wallId,endpoint,p){layout=deepCopy(base);const wall=layout.walls.find(w=>w.id===wallId);if(!wall)return;wall[endpoint]={x:p.x,y:p.y};updateOpeningsForWall(wall);}
function moveOpening(base,wallId,index,p){layout=deepCopy(base);const wall=layout.walls.find(w=>w.id===wallId),op=wall?.openings?.[index];if(!wall||!op)return;const pr=segmentProjection(p,wall.start,wall.end),len=wallLength(wall);op.offset_m=clamp(pr.t*len-op.width_m/2,0,Math.max(0,len-op.width_m));}
function deleteSelection(){if(!selected.size)return;edit(()=>{for(const key of selected){if(key.startsWith('wall:'))layout.walls=layout.walls.filter(w=>w.id!==key.slice(5));else if(key.startsWith('router:')){const id=key.slice(7);layout.routers=layout.routers.filter(r=>r.id!==id);if(layout.metadata?.router_names)delete layout.metadata.router_names[id];}else if(key.startsWith('opening:')){const [,wid,idx]=key.split(':');const w=layout.walls.find(w=>w.id===wid);if(w)w.openings.splice(Number(idx),1);}}selected.clear();},'Selection deleted');}
function doUndo(){if(!undoStack.length)return;redoStack.push(snapshot());layout=undoStack.pop();selected.clear();loadBackground();persist();refreshUI();draw();schedulePrediction(false,120);showToast('Undo complete.');}
function doRedo(){if(!redoStack.length)return;undoStack.push(snapshot());layout=redoStack.pop();selected.clear();loadBackground();persist();refreshUI();draw();schedulePrediction(false,120);showToast('Redo complete.');}
function copySelected(){const copied=[];for(const key of selected){if(key.startsWith('wall:')){const w=layout.walls.find(w=>w.id===key.slice(5));if(w)copied.push({type:'wall',value:deepCopy(w)});}else if(key.startsWith('router:')){const r=layout.routers.find(r=>r.id===key.slice(7));if(r)copied.push({type:'router',value:deepCopy(r),name:safeName(r.id)});}else if(key.startsWith('opening:')){const [,wid,idx]=key.split(':');const w=layout.walls.find(w=>w.id===wid);if(w?.openings?.[Number(idx)])copied.push({type:'opening',wallId:wid,value:deepCopy(w.openings[Number(idx)])});}}if(copied.length){clipboardItems=copied;showToast(`${copied.length} item(s) copied.`);}}
function pasteClipboard(){if(!clipboardItems?.length)return;const before=snapshot(),newSelected=new Set();for(const item of clipboardItems){if(item.type==='wall'){const w=deepCopy(item.value);const oldId=w.id;w.id=uid('wall');w.start.x+=.5;w.start.y+=.5;w.end.x+=.5;w.end.y+=.5;layout.walls.push(w);newSelected.add(`wall:${w.id}`);}else if(item.type==='router'){const r=deepCopy(item.value);r.id=uid('router');r.x+=.5;r.y+=.5;layout.routers.push(r);layout.metadata.router_names[r.id]=`${item.name||'Router'} copy`;newSelected.add(`router:${r.id}`);}else if(item.type==='opening'){const w=layout.walls.find(w=>w.id===item.wallId);if(w){w.openings=w.openings||[];const op=deepCopy(item.value);op.offset_m=clamp(op.offset_m+.5,0,Math.max(0,wallLength(w)-op.width_m));w.openings.push(op);newSelected.add(`opening:${w.id}:${w.openings.length-1}`);}}}selected.clear();newSelected.forEach(k=>selected.add(k));commit(before,'Pasted selection');}
function updateRouterChannelOptions(){const band=Number($('routerBand').value)||2.4;const select=$('routerChannel');const existing=Number(select.value);const channels=band===2.4?[1,2,3,4,5,6,7,8,9,10,11,12,13,14]:[36,40,44,48,52,56,60,64,100,104,108,112,116,120,124,128,132,136,140,144,149,153,157,161,165];select.replaceChildren(...channels.map(n=>{const o=document.createElement('option');o.value=String(n);o.textContent=String(n);return o;}));select.value=channels.includes(existing)?String(existing):String(band===2.4?1:36);}
function showPanel(which){currentPanel=which;document.querySelectorAll('.inspector-tab').forEach(t=>t.classList.toggle('active',t.dataset.panel===which));$('propertiesPanel').hidden=which!=='properties';$('routersPanel').hidden=which!=='routers';$('wifiPanel').hidden=which!=='wifi';$('optimizerPanel').hidden=which!=='optimizer';$('calibrationPanel').hidden=which!=='calibration';if(which==='wifi'){renderHeatmapLegend();if(predictionData)updatePredictionStats(predictionData,0);}}
function refreshUI(){
  $('layoutName').value=layout.name||'My floor plan';$('wallCount').textContent=`${layout.walls.length} wall${layout.walls.length===1?'':'s'}`;$('routerCount').textContent=`${layout.routers.length} router${layout.routers.length===1?'':'s'}`;$('routerTabCount').textContent=String(layout.routers.length);$('selectionLabel').textContent=selected.size?`${selected.size} selected`:'Nothing selected';$('undoBtn').disabled=!undoStack.length;$('redoBtn').disabled=!redoStack.length;$('scaleLabel').textContent=`Grid ${gridStep.toFixed(2)} m`;
  const keys=[...selected],walls=selectedWallIds(),routers=selectedRouterIds(),opening=selectedOpening();$('wallProperties').hidden=!(keys.length===1&&walls.length===1);$('routerProperties').hidden=!(keys.length===1&&routers.length===1);$('openingProperties').hidden=!(keys.length===1&&opening);$('multiProperties').hidden=keys.length<=1;$('canvasProperties').hidden=keys.length!==0;
  if(keys.length>1){$('inspectorTitle').textContent='Multiple items';$('selectionTypeChip').textContent='MULTI';$('inspectorDescription').textContent='Move, copy or delete the selected items together.';$('multiSummary').textContent=`${keys.length} items selected · ${walls.length} walls · ${routers.length} routers`;}else if(walls.length===1){const w=layout.walls.find(w=>w.id===walls[0]);$('inspectorTitle').textContent='Wall properties';$('selectionTypeChip').textContent='WALL';$('inspectorDescription').textContent=`${wallLength(w).toFixed(2)} m long · ID ${w.id}`;$('wallMaterial').value=w.material;$('wallThickness').value=w.thickness_m;$('openingList').replaceChildren();if(!w.openings?.length){const em=document.createElement('div');em.className='opening-list-empty';em.textContent='No openings. Add a doorway, closed door or window.';$('openingList').append(em);}else w.openings.forEach((op,i)=>{const row=document.createElement('div');row.className='opening-item';const span=document.createElement('span');span.textContent=`${titleCase(op.kind.replace('_',' '))} · ${op.width_m.toFixed(2)} m`;const btn=document.createElement('button');btn.type='button';btn.title='Select opening';btn.textContent='›';btn.addEventListener('click',()=>{selected.clear();selected.add(`opening:${w.id}:${i}`);refreshUI();draw();});row.append(span,btn);$('openingList').append(row);});}else if(routers.length===1){const r=layout.routers.find(r=>r.id===routers[0]);$('inspectorTitle').textContent=safeName(r.id);$('selectionTypeChip').textContent='ROUTER';$('inspectorDescription').textContent=`${r.band_ghz} GHz · channel ${r.channel}`;$('routerName').value=safeName(r.id);$('routerPower').value=r.tx_power_dbm;$('routerGain').value=r.antenna_gain_dbi;$('routerBand').value=String(r.band_ghz);updateRouterChannelOptions();$('routerChannel').value=String(r.channel);$('routerX').value=r.x.toFixed(2);$('routerY').value=r.y.toFixed(2);}else if(opening){const w=layout.walls.find(w=>w.id===opening.wallId),op=w?.openings?.[opening.index];if(op){$('inspectorTitle').textContent=titleCase(op.kind.replace('_',' '));$('selectionTypeChip').textContent='OPENING';$('inspectorDescription').textContent=`On wall ${w.id}`;$('openingKind').value=op.kind;$('openingOffset').value=op.offset_m.toFixed(2);$('openingWidth').value=op.width_m.toFixed(2);$('openingMaterial').value=op.material||'';}}else{$('inspectorTitle').textContent='Canvas';$('selectionTypeChip').textContent='READY';$('inspectorDescription').textContent=layout.walls.length?'Select a wall, opening or router to edit its properties.':'Select a tool and draw your home to scale.';}
  $('routerList').replaceChildren();if(!layout.routers.length){const p=document.createElement('div');p.className='opening-list-empty';p.textContent='No routers yet. Choose Router and click on the canvas.';$('routerList').append(p);}layout.routers.forEach((r,i)=>{const b=document.createElement('button');b.className='router-card'+(selected.has(`router:${r.id}`)?' selected':'');b.type='button';const bubble=document.createElement('span');bubble.className='router-bubble';bubble.textContent='⌁';const info=document.createElement('span');info.className='router-info';const strong=document.createElement('strong');strong.textContent=safeName(r.id);const small=document.createElement('small');small.textContent=`${r.band_ghz} GHz · Ch ${r.channel} · ${r.tx_power_dbm} dBm`;info.append(strong,small);const chev=document.createElement('span');chev.className='chevron';chev.textContent='›';b.append(bubble,info,chev);b.addEventListener('click',()=>{selected.clear();selected.add(`router:${r.id}`);showPanel('properties');refreshUI();draw();});$('routerList').append(b);});$('emptyState').hidden=!shouldShowEmptyState();
}
function applyWallProperty(field,value){const ids=selectedWallIds();if(!ids.length)return;edit(()=>layout.walls.filter(w=>ids.includes(w.id)).forEach(w=>{w[field]=value;}),`${field==='thickness_m'?'Thickness':'Material'} updated`);}
function applyRouterProperty(field,value){const ids=selectedRouterIds();if(ids.length!==1)return;edit(()=>{const r=layout.routers.find(r=>r.id===ids[0]);if(r){r[field]=value;if(field==='band_ghz'){const allowed=value===2.4?[1,2,3,4,5,6,7,8,9,10,11,12,13,14]:[36,40,44,48,52,56,60,64,100,104,108,112,116,120,124,128,132,136,140,144,149,153,157,161,165];if(!allowed.includes(r.channel))r.channel=allowed[0];}}},'Router updated');}
function applyOpeningProperty(field,value){const sel=selectedOpening();if(!sel)return;edit(()=>{const w=layout.walls.find(w=>w.id===sel.wallId),op=w?.openings?.[sel.index];if(!op)return;if(field==='kind'){op.kind=value;if(value==='window')op.material='glass';else if(value==='closed_door')op.material='wood';else delete op.material;}else if(field==='material'){if(value)op.material=value;else delete op.material;}else op[field]=value;const len=wallLength(w);op.width_m=clamp(op.width_m,.1,Math.max(.1,len));op.offset_m=clamp(op.offset_m,0,Math.max(0,len-op.width_m));},'Opening updated');}
function keyDown(e){if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName)&&!['Escape'].includes(e.key))return;if(e.code==='Space'){spaceDown=true;e.preventDefault();}if(e.key==='Escape'){if(calibration.active){calibration.active=false;calibration.points=[];setStatus('Scale calibration cancelled');draw();}else if(pendingWallStart){pendingWallStart=null;wallPreview=null;draw();setStatus('Wall chain cancelled');}else {selected.clear();setTool('select');refreshUI();draw();}return;}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();e.shiftKey?doRedo():doUndo();return;}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='y'){e.preventDefault();doRedo();return;}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='c'){e.preventDefault();copySelected();return;}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='v'){e.preventDefault();pasteClipboard();return;}if(e.key==='Delete'||e.key==='Backspace'){deleteSelection();return;}if(e.key==='v'||e.key==='V')setTool('select');if(e.key==='w'||e.key==='W')setTool('wall');if(e.key==='r'||e.key==='R')setTool('room');if(e.key==='o'||e.key==='O')setTool('opening');if(e.key==='a'||e.key==='A')setTool('router');}
function keyUp(e){if(e.code==='Space')spaceDown=false;}
function pointerDown(e){canvas.focus();canvas.setPointerCapture(e.pointerId);const screen=clientPoint(e);pointerScreen=screen;const world=snapPoint(toWorld(screen),screen,e.shiftKey);if(surveyClickMode){
  surveyClickMode=false;
  const band=Number($('surveyBand').value);
  const selectedRouterIdsNow=selectedRouterIds();const ap=layout.routers.find(router=>selectedRouterIdsNow.includes(router.id)&&Number(router.band_ghz)===band)||layout.routers.find(router=>Number(router.band_ghz)===band);
  if(!ap){showToast(`No router configured for ${band} GHz. Add a router on that band first.`);return;}
  const rssi=Number($('surveyRssi').value);
  if(!Number.isFinite(rssi)||rssi < -120||rssi > 0){showToast('Measured RSSI must be between -120 and 0 dBm.');return;}
  surveyMeasurements.push({x:world.x,y:world.y,rssi_dbm:rssi,router_id:ap.id,band_ghz:ap.band_ghz,tx_power_dbm:ap.tx_power_dbm,antenna_gain_dbi:ap.antenna_gain_dbi,layout_id:layout.layout_id||'editor-layout',source:'manual_map_measurement'});
  renderSurveyMeasurements();showPanel('calibration');showToast('Measurement recorded; distance and wall loss will be derived from the layout.');return;
}if(spaceDown||e.button===1){panDrag={screen,startOx:camera.ox,startOy:camera.oy};return;}if(calibration.active){handleCalibrationClick(screen);return;}if(tool==='wall'){const p=snapPoint(toWorld(screen),screen,e.shiftKey);if(!pendingWallStart){pendingWallStart=p;setStatus('Wall started · click next point to continue, Esc to finish');draw();}else{const start=pendingWallStart;addWall(start,p);pendingWallStart=p;draw();}return;}if(tool==='room'){roomDrag={start:world,current:world,screenStart:screen};draw();return;}if(tool==='router'){createRouter(world);return;}if(tool==='opening'){const hit=hitTest(screen);if(hit?.type==='wall'){const wall=layout.walls.find(w=>w.id===hit.id);addOpening(wall,openMenuTarget||'doorway');}else showToast('Click directly on a wall to add an opening.');return;}
  const hit=hitTest(screen);if(hit){const key=targetKey(hit);if(e.shiftKey){if(selected.has(key))selected.delete(key);else selected.add(key);refreshUI();draw();return;}if(!selected.has(key)){selected.clear();selected.add(key);}refreshUI();const base=snapshot();if(hit.type==='endpoint')activeDrag={kind:'endpoint',wallId:hit.wallId,endpoint:hit.endpoint,startWorld:world,before:base};else if(hit.type==='opening')activeDrag={kind:'opening',wallId:hit.wallId,index:hit.index,startWorld:world,before:base};else activeDrag={kind:'move',startWorld:world,before:base};}else{if(!e.shiftKey)selected.clear();activeDrag=null;refreshUI();}draw();}
function pointerMove(e){const screen=clientPoint(e);pointerScreen=screen;const raw=toWorld(screen);$('coordinateLabel').textContent=`x ${raw.x.toFixed(2)} m · y ${raw.y.toFixed(2)} m`;if(panDrag){camera.ox=panDrag.startOx+(screen.x-panDrag.screen.x);camera.oy=panDrag.startOy+(screen.y-panDrag.screen.y);draw();return;}if(calibration.active){draw();return;}if(activeDrag){const delta={x:raw.x-activeDrag.startWorld.x,y:raw.y-activeDrag.startWorld.y};if(activeDrag.kind==='endpoint'){let p=snapPoint(raw,screen,e.shiftKey,activeDrag.wallId);moveEndpoint(activeDrag.before,activeDrag.wallId,activeDrag.endpoint,p);}else if(activeDrag.kind==='opening'){moveOpening(activeDrag.before,activeDrag.wallId,activeDrag.index,raw);}else translateSelection(activeDrag.before,delta.x,delta.y);refreshUI();draw();queueDragPreview();updateHoverProbe(screen);return;}if(roomDrag){let p=snapPoint(raw,screen,e.shiftKey);if(e.shiftKey){const dx=Math.abs(p.x-roomDrag.start.x),dy=Math.abs(p.y-roomDrag.start.y),s=Math.max(dx,dy);p={x:roomDrag.start.x+Math.sign(p.x-roomDrag.start.x)*s,y:roomDrag.start.y+Math.sign(p.y-roomDrag.start.y)*s};}roomDrag.current=p;draw();return;}if(tool==='wall'&&pendingWallStart){let end=snapPoint(raw,screen,e.shiftKey);if(e.shiftKey){const dx=Math.abs(end.x-pendingWallStart.x),dy=Math.abs(end.y-pendingWallStart.y);if(dx>=dy)end.y=pendingWallStart.y;else end.x=pendingWallStart.x;}wallPreview={start:pendingWallStart,end};draw();return;}updateHoverProbe(screen);draw();}
function pointerUp(e){if(panDrag){panDrag=null;return;}if(activeDrag){const before=activeDrag.before;activeDrag=null;if(JSON.stringify(before)!==JSON.stringify(layout)){undoStack.push(before);if(undoStack.length>120)undoStack.shift();redoStack=[];persist();refreshUI();draw();showToast('Moved selection.');}if(dragPreviewTimer!==null){clearTimeout(dragPreviewTimer);dragPreviewTimer=null;}schedulePrediction(false,25);return;}if(roomDrag){const r=roomDrag;roomDrag=null;addRoom(r.start,r.current);return;}}
function wheel(e){e.preventDefault();const anchor=clientPoint(e);setZoom(e.deltaY<0?1.12:.89,anchor);}
function handleCalibrationClick(screen){if(!imageElement){calibration.active=false;showToast('Load a background image first.');return;}let px;if(photoCalibrated&&currentCalibration()){const c=currentCalibration(),sf=camera.scale*c.distance/c.len,X=(screen.x-camera.ox)/sf,Y=(screen.y-camera.oy)/sf,du=X*Math.cos(c.angle)-Y*Math.sin(c.angle),dv=X*Math.sin(c.angle)+Y*Math.cos(c.angle);px={x:c.p0.x+du,y:c.p0.y+dv};}else{updatePhotoFit();if(!photoFit||screen.x<photoFit.x||screen.y<photoFit.y||screen.x>photoFit.x+imageElement.naturalWidth*photoFit.scale||screen.y>photoFit.y+imageElement.naturalHeight*photoFit.scale){showToast('Click inside the background photo.');return;}px={x:(screen.x-photoFit.x)/photoFit.scale,y:(screen.y-photoFit.y)/photoFit.scale};}calibration.points.push(px);if(calibration.points.length===1){setStatus('Scale calibration: click the second reference point');showToast('First point set. Click the second point.',true);draw();return;}const p0=calibration.points[0],p1=calibration.points[1],distanceM=Number($('calibrationDistance').value);if(dist(p0,p1)<3||!(distanceM>0)){calibration.points=[];setStatus('Scale calibration points too close; start again');showToast('Choose two points farther apart.');return;}edit(()=>{layout.background_image.scale={pixel_start:[p0.x,p0.y],pixel_end:[p1.x,p1.y],distance_m:distanceM};},'Background scale calibrated');photoCalibrated=true;calibration.active=false;calibration.points=[];setStatus(`Photo calibrated · ${distanceM} m`);draw();}
function beginBackgroundCalibration(){if(!imageElement){showToast('Import a floor-plan photo first.');return;}calibration.active=true;calibration.points=[];calibration.distanceM=Number($('calibrationDistance').value)||5;showPanel('properties');setStatus('Scale calibration: click the first reference point on the photo');showToast('Click the first known point on the background photo.',true);refreshUI();draw();}
function handleFileImport(file){const reader=new FileReader();reader.onload=()=>{try{importLayoutObject(JSON.parse(reader.result));}catch(err){showToast(`Import failed: ${err.message}`);}};reader.onerror=()=>showToast('Could not read JSON file.');reader.readAsText(file);}
function handleBackgroundUpload(file){const reader=new FileReader();reader.onload=()=>{const data=String(reader.result);photoCalibrated=false;edit(()=>{layout.background_image={path:data,scale:{pixel_start:[0,0],pixel_end:[100,0],distance_m:1}};},'Background photo added');loadBackground();photoCalibrated=false;setTimeout(()=>{if(imageElement){updatePhotoFit();draw();if(!$('calibrationDialog').open)$('calibrationDialog').showModal();}},160);};reader.onerror=()=>showToast('Could not read image file.');reader.readAsDataURL(file);}
async function loadPreset(name){if(!name)return;try{const res=await fetch(`../examples/presets/${name}.json`);if(!res.ok)throw new Error(`Preset request failed (${res.status}).`);const raw=await res.json();importLayoutObject(raw);$('presetSelect').value=name;showToast(`${raw.name||titleCase(name)} loaded.`);}catch(err){showToast(`Could not load preset: ${err.message}. Start the project from its root directory with python -m http.server.`);}}
function optimizerApiBase(){return getApiBase();}
function formatOptimizerMetric(value, suffix='', digits=1){return Number.isFinite(Number(value))?`${Number(value).toFixed(digits)}${suffix}`:'—';}
function updateOptimizerMetrics(before,after){const fields=[['Coverage','coverage_percentage','%','optimizerBeforeCoverage','optimizerAfterCoverage'],['Dead area','dead_area_m2',' m²','optimizerBeforeDead','optimizerAfterDead'],['P5 throughput','p5_throughput_mbps',' Mbps','optimizerBeforeP5','optimizerAfterP5'],['Health','health_score',' / 100','optimizerBeforeHealth','optimizerAfterHealth']];for(const [label,key,suffix,bid,aid] of fields){$(bid).textContent=formatOptimizerMetric(before?.[key],suffix);$(aid).textContent=`After: ${formatOptimizerMetric(after?.[key],suffix)}`;}}
function renderOptimizerExplanations(items){const container=$('optimizerExplanations');container.replaceChildren();if(!items?.length){const note=document.createElement('span');note.className='muted-note';note.textContent='No verified router explanation available.';container.append(note);return;}items.forEach((item,index)=>{const card=document.createElement('div');card.className='optimizer-router-explanation';const title=document.createElement('strong');title.textContent=`Router ${index+1} · ${item.router_id} · (${Number(item.position_m.x).toFixed(2)}, ${Number(item.position_m.y).toFixed(2)}) m`;const detail=document.createElement('p');detail.textContent=item.reason;const verified=document.createElement('p');verified.textContent=`Physics verification · ${item.verification}`;verified.style.marginTop='5px';verified.style.color='#6edcca';card.append(title,detail,verified);container.append(card);});}
function updateOptimizerProgress(event){const pct=Math.max(0,Math.min(100,Number(event.progress_pct)||0));$('optimizerProgressBar').style.width=`${pct}%`;$('optimizerProgressPct').textContent=`${pct.toFixed(0)}%`;$('optimizerProgressLabel').textContent=`${event.stage||'Searching'} · ${Number(event.elapsed_s||0).toFixed(1)} s · ${event.evaluations||0} evaluations`;$('optimizerStatus').textContent=event.stage==='complete'?'VERIFIED':'SEARCHING';}
function handleOptimizerEvent(name,data){if(name==='progress'){updateOptimizerProgress(data);return;}if(name==='error')throw new Error(data.message||data.error||'Optimizer failed');if(name==='result'){optimizerResult=data;optimizerGhosts=(data.routers||[]).map(r=>({...r}));$('optimizerEyebrow').textContent=data.proposal_engine_used==='onnx_unet'?'AI PROPOSES · PHYSICS VERIFIES':'PHYSICS FALLBACK · PHYSICS VERIFIES';$('optimizerStatus').textContent=data.physics_verified?'PHYSICS VERIFIED':'PROPOSAL READY';$('optimizerProgressBar').style.width='100%';$('optimizerProgressPct').textContent='100%';$('optimizerProgressLabel').textContent=`Done · ${Number(data.total_elapsed_s||0).toFixed(2)} s · ${data.evaluations||0} evaluations`;updateOptimizerMetrics(data.before_metrics,data.after_metrics);renderOptimizerExplanations(data.per_router_explanations);$('applyOptimizerBtn').disabled=!data.routers?.length;$('clearOptimizerGhostsBtn').disabled=!optimizerGhosts.length;$('optimizerError').hidden=true;$('statusMessage').textContent=`Optimizer finished · ${data.proposal_engine_used||'AI'} proposal · physics verified`;draw();showToast(`Optimizer found ${data.router_count} router position(s). Review ghosts, then Apply.`);}}
async function runOptimizer(){if(!layout.walls.length||!layout.routers.length){showToast('Draw a floor plan and add at least one router first.');return;}if(optimizerController)optimizerController.abort();optimizerController=new AbortController();optimizerResult=null;optimizerGhosts=[];draw();$('applyOptimizerBtn').disabled=true;$('clearOptimizerGhostsBtn').disabled=true;$('runOptimizerBtn').disabled=true;$('optimizerError').hidden=true;$('optimizerProgressBar').style.width='0%';$('optimizerProgressPct').textContent='0%';$('optimizerStatus').textContent='STARTING';$('optimizerProgressLabel').textContent='Connecting to optimizer…';const body={layout:deepCopy(layout),router_count:Math.max(1,Math.min(16,Number($('optimizerRouterCount').value)||layout.routers.length)),find_minimum:$('optimizerFindMinimum').checked,max_router_count:6,target_coverage_pct:Math.max(1,Math.min(100,Number($('optimizerTarget').value)||95)),objective_preset:$('optimizerObjective').value,time_budget_s:Math.max(.1,Math.min(120,Number($('optimizerBudget').value)||10)),min_wall_distance_m:Math.max(0,Math.min(5,Number($('optimizerWallClearance').value)||0)),seed:Math.trunc(Number($('optimizerSeed').value)||20261010),physics_cell_size_m:.5};try{const response=await fetch(`${optimizerApiBase()}/api/optimize/stream`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:optimizerController.signal});if(!response.ok){let detail={};try{detail=await response.json();}catch{}throw new Error(detail.message||detail.error||`HTTP ${response.status}`);}if(!response.body)throw new Error('Streaming response body unavailable.');const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let splitAt;while((splitAt=buffer.indexOf('\n\n'))>=0){const block=buffer.slice(0,splitAt);buffer=buffer.slice(splitAt+2);let eventName='message',dataText='';for(const line of block.split(/\r?\n/)){if(line.startsWith('event:'))eventName=line.slice(6).trim();else if(line.startsWith('data:'))dataText+=line.slice(5).trim();}if(dataText){const datum=JSON.parse(dataText);handleOptimizerEvent(eventName,datum);}}}if(!optimizerResult)throw new Error('Optimizer stream ended before a final result.');}catch(err){if(err.name==='AbortError')return;$('optimizerStatus').textContent='FAILED';$('optimizerError').hidden=false;$('optimizerError').textContent=err.message;$('optimizerProgressLabel').textContent='Optimization failed';showToast(`Optimization failed: ${err.message}`);}finally{$('runOptimizerBtn').disabled=false;optimizerController=null;}}
function applyOptimizerResult(){if(!optimizerResult?.routers?.length)return;const before=snapshot();layout.routers=deepCopy(optimizerResult.routers);layout.metadata=layout.metadata||{};layout.metadata.router_names=layout.metadata.router_names||{};layout.routers.forEach((r,i)=>{if(!layout.metadata.router_names[r.id])layout.metadata.router_names[r.id]=`Optimized router ${i+1}`;});optimizerGhosts=[];selected.clear();layout.routers.forEach(r=>selected.add(`router:${r.id}`));commit(before,'Physics-verified optimizer positions applied');refreshUI();draw();$('applyOptimizerBtn').disabled=true;$('clearOptimizerGhostsBtn').disabled=true;showToast('Verified router positions applied to the layout.');}
function clearOptimizerSuggestions(){optimizerGhosts=[];optimizerResult=null;$('applyOptimizerBtn').disabled=true;$('clearOptimizerGhostsBtn').disabled=true;$('optimizerStatus').textContent='READY';draw();}
function renderSurveyMeasurements(){ $('surveyCount').textContent=`${surveyMeasurements.length} points`;const el=$('surveyMeasurementList');el.replaceChildren();surveyMeasurements.forEach((m,i)=>{const row=document.createElement('div');row.className='legend-key';row.textContent=`${i+1}. (${m.x.toFixed(2)}, ${m.y.toFixed(2)}) m · ${m.rssi_dbm} dBm`;el.append(row);});}
async function runCalibration(){if(surveyMeasurements.length<3){showToast('Add or import at least three measurements.');return;}const api=optimizerApiBase();$('calibrateSurveyBtn').disabled=true;$('calibrationResults').textContent='Fitting bounded parameters and residual correction…';try{const response=await fetch(`${api}/api/calibrate`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({layout,measurements:surveyMeasurements,save:false})});const result=await response.json();if(!response.ok)throw new Error(result.message||result.error||`HTTP ${response.status}`);layout.metadata=layout.metadata||{};layout.metadata.calibration=result.calibration||{parameters:result.parameters,sample_count:result.sample_count,rmse_before_db:result.rmse_before_db,rmse_after_db:result.rmse_after_db,loo_rmse_db:result.loo_rmse_db};persist();const looText=Number.isFinite(result.loo_rmse_db)?`${result.loo_rmse_db.toFixed(2)} dB`:'N/A (need at least 5 measurements)';$('calibrationResults').textContent=`Path-loss exponent ${result.parameters.path_loss_exponent.toFixed(3)} · material scale ${result.parameters.material_loss_scale.toFixed(3)} · TX offset ${result.parameters.tx_offset_db.toFixed(2)} dB. RMSE ${result.rmse_before_db.toFixed(2)} → ${result.rmse_after_db.toFixed(2)} dB; global-model leave-one-out ${looText}.`;showToast('Calibration fitted and saved in layout metadata.');schedulePrediction(false,0);}catch(e){$('calibrationResults').textContent=`Calibration failed: ${e.message}`;showToast(e.message);}finally{$('calibrateSurveyBtn').disabled=false;}}
function suggestMeasureNext(){if(!layout.walls.length){$('measureNextResult').textContent='Draw a floor plan first.';return;}const xs=layout.walls.flatMap(w=>[w.start.x,w.end.x]),ys=layout.walls.flatMap(w=>[w.start.y,w.end.y]);let best=null,bestScore=-1;for(let x=Math.min(...xs);x<=Math.max(...xs);x+=.5)for(let y=Math.min(...ys);y<=Math.max(...ys);y+=.5){const d=surveyMeasurements.length?Math.min(...surveyMeasurements.map(m=>Math.hypot(x-m.x,y-m.y))):Infinity;const routerD=layout.routers.length?Math.min(...layout.routers.map(r=>Math.hypot(x-r.x,y-r.y))):1;const score=Math.min(d,8)+Math.min(routerD,8)*.25;if(score>bestScore){bestScore=score;best={x,y};}}if(best){$('measureNextResult').textContent=`Suggested next point: x=${best.x.toFixed(2)} m, y=${best.y.toFixed(2)} m (heuristic: far from existing samples and routers). Click “Record measurement” then click near this point.`;}}
function importSurveyCsv(file){const reader=new FileReader();reader.onload=()=>{try{const lines=String(reader.result).trim().split(/\r?\n/),headers=lines.shift().split(',').map(s=>s.trim());const idx=k=>headers.indexOf(k);if(idx('x')<0||idx('y')<0||idx('rssi_dbm')<0)throw new Error('CSV must contain x,y,rssi_dbm columns');const parsed=[];for(const [lineIndex,line] of lines.entries()){if(!line.trim())continue;const cols=line.split(','),sample={x:Number(cols[idx('x')]),y:Number(cols[idx('y')]),rssi_dbm:Number(cols[idx('rssi_dbm')]),band_ghz:idx('band_ghz')>=0?Number(cols[idx('band_ghz')]):2.4,tx_power_dbm:idx('tx_power_dbm')>=0?Number(cols[idx('tx_power_dbm')]):20,distance_m:idx('distance_m')>=0?Number(cols[idx('distance_m')]):1,wall_loss_db:idx('wall_loss_db')>=0?Number(cols[idx('wall_loss_db')]):0,layout_id:layout.layout_id||'editor-layout',source:'phone_csv'};if(![sample.x,sample.y,sample.rssi_dbm,sample.band_ghz,sample.tx_power_dbm,sample.distance_m,sample.wall_loss_db].every(Number.isFinite))throw new Error(`row ${lineIndex+2} contains a non-numeric value`);if(sample.rssi_dbm < -120||sample.rssi_dbm > 0)throw new Error(`row ${lineIndex+2} RSSI must be between -120 and 0 dBm`);if(sample.distance_m<=0||![2.4,5,6].some(b=>Math.abs(sample.band_ghz-b)<.2))throw new Error(`row ${lineIndex+2} has invalid distance or band`);parsed.push(sample);}if(!parsed.length)throw new Error('CSV has no measurement rows');surveyMeasurements.push(...parsed);renderSurveyMeasurements();showToast(`Imported ${parsed.length} measurements.`);}catch(e){showToast(`CSV import failed: ${e.message}`);}};reader.readAsText(file);}
function wire(){document.querySelectorAll('[data-tool]').forEach(b=>b.addEventListener('click',()=>setTool(b.dataset.tool)));canvas.addEventListener('pointerdown',pointerDown);canvas.addEventListener('pointermove',pointerMove);canvas.addEventListener('pointerup',pointerUp);canvas.addEventListener('pointercancel',pointerUp);canvas.addEventListener('wheel',wheel,{passive:false});window.addEventListener('keydown',keyDown);window.addEventListener('keyup',keyUp);window.addEventListener('blur',()=>{spaceDown=false;panDrag=null;});window.addEventListener('resize',resizeCanvas);new ResizeObserver(resizeCanvas).observe(wrap);
  $('undoBtn').addEventListener('click',doUndo);$('redoBtn').addEventListener('click',doRedo);$('exportBtn').addEventListener('click',exportLayout);$('importBtn').addEventListener('click',()=>$('importFile').click());$('importFile').addEventListener('change',e=>{const f=e.target.files?.[0];if(f)handleFileImport(f);e.target.value='';});$('backgroundBtn').addEventListener('click',()=>$('backgroundFile').click());$('backgroundFile').addEventListener('change',e=>{const f=e.target.files?.[0];if(f)handleBackgroundUpload(f);e.target.value='';});$('calibrateBtn').addEventListener('click',()=>{if(!imageElement){$('backgroundFile').click();return;}if($('calibrationDialog').showModal)$('calibrationDialog').showModal();else beginBackgroundCalibration();});$('calibrationForm').addEventListener('submit',e=>{if(e.submitter?.id==='beginCalibrationBtn'){e.preventDefault();$('calibrationDialog').close();beginBackgroundCalibration();}});$('zoomInBtn').addEventListener('click',()=>setZoom(1.15));$('zoomOutBtn').addEventListener('click',()=>setZoom(.87));$('fitBtn').addEventListener('click',fitView);$('gridToggle').addEventListener('click',()=>{gridVisible=!gridVisible;$('gridToggle').setAttribute('aria-pressed',String(gridVisible));$('gridToggle').querySelector('.toggle-dot').classList.toggle('on',gridVisible);draw();});$('presetSelect').addEventListener('change',e=>loadPreset(e.target.value));$('openingToolKind').addEventListener('change',e=>{openMenuTarget=e.target.value;});$('emptyRoomBtn').addEventListener('click',()=>setTool('room'));$('gridSize').addEventListener('change',e=>{gridStep=Number(e.target.value)||.25;draw();refreshUI();});$('layoutName').addEventListener('change',()=>{layout.name=$('layoutName').value.trim()||'My floor plan';persist();});$('defaultMaterial').addEventListener('change',()=>{});$('defaultThickness').addEventListener('change',()=>{const v=Number($('defaultThickness').value);$('defaultThickness').value=clamp(v||.1,.03,1).toFixed(2);});
  document.querySelectorAll('[data-thickness]').forEach(b=>b.addEventListener('click',()=>{const t=Number(b.dataset.thickness),m=b.dataset.material;$('defaultThickness').value=t.toFixed(2);$('defaultMaterial').value=m;if(selectedWallIds().length){const ids=selectedWallIds();edit(()=>layout.walls.filter(w=>ids.includes(w.id)).forEach(w=>{w.thickness_m=t;w.material=m;}),'Wall preset applied');}else showToast('Preset set for new walls.');}));$('wallMaterial').addEventListener('change',e=>applyWallProperty('material',e.target.value));$('wallThickness').addEventListener('change',e=>{const v=clamp(Number(e.target.value)||.1,.03,1);e.target.value=v.toFixed(2);applyWallProperty('thickness_m',v);});$('addDoorwayBtn').addEventListener('click',()=>addSelectedWallOpening('doorway'));$('addWindowBtn').addEventListener('click',()=>addSelectedWallOpening('window'));$('addClosedDoorBtn').addEventListener('click',()=>addSelectedWallOpening('closed_door'));$('addRouterBtn').addEventListener('click',()=>{showPanel('properties');setTool('router');showToast('Click anywhere on the floor plan to place a router.');});$('deleteSelectedBtn').addEventListener('click',deleteSelection);$('deleteOpeningBtn').addEventListener('click',deleteSelection);
  document.querySelectorAll('[data-panel]').forEach(b=>b.addEventListener('click',()=>showPanel(b.dataset.panel)));$('openingKind').addEventListener('change',e=>applyOpeningProperty('kind',e.target.value));$('openingOffset').addEventListener('change',e=>applyOpeningProperty('offset_m',Math.max(0,Number(e.target.value)||0)));$('openingWidth').addEventListener('change',e=>applyOpeningProperty('width_m',Math.max(.1,Number(e.target.value)||.9)));$('openingMaterial').addEventListener('change',e=>applyOpeningProperty('material',e.target.value));
  updateRouterChannelOptions();$('routerBand').addEventListener('change',()=>{updateRouterChannelOptions();applyRouterProperty('band_ghz',Number($('routerBand').value));});$('routerChannel').addEventListener('change',e=>applyRouterProperty('channel',Number(e.target.value)));$('routerPower').addEventListener('change',e=>applyRouterProperty('tx_power_dbm',clamp(Number(e.target.value)||18,-10,30)));$('routerGain').addEventListener('change',e=>applyRouterProperty('antenna_gain_dbi',clamp(Number(e.target.value)||3,-5,20)));$('routerX').addEventListener('change',e=>applyRouterPosition('x',Number(e.target.value)||0));$('routerY').addEventListener('change',e=>applyRouterPosition('y',Number(e.target.value)||0));$('routerName').addEventListener('change',e=>{const ids=selectedRouterIds();if(ids.length===1){layout.metadata.router_names[ids[0]]=e.target.value.trim()||ids[0];persist();refreshUI();draw();}});
  // Show the effective API address. A saved 127.0.0.1/localhost value is
  // dropped when the page is served from a public host (e.g. Render).
  let savedApi=null;try{savedApi=localStorage.getItem(API_BASE_STORAGE_KEY);if(savedApi&&isStaleSavedApiBase(savedApi,window.location)){localStorage.removeItem(API_BASE_STORAGE_KEY);savedApi=null;}}catch(e){}
  $('apiBase').value=resolveApiBase(savedApi,window.location);
  $('apiBase').addEventListener('change',()=>{const typed=normalizeApiBase($('apiBase').value),fallback=defaultApiBase(window.location);
    // Empty or same-as-default input means "use the default"; only a real override is remembered.
    try{if(!typed||typed===fallback)localStorage.removeItem(API_BASE_STORAGE_KEY);else localStorage.setItem(API_BASE_STORAGE_KEY,typed);}catch(e){}
    $('apiBase').value=typed||fallback;schedulePrediction(false,80);});
  $('refreshPredictionBtn').addEventListener('click',()=>schedulePrediction(false,0));
  $('predictionEngine').addEventListener('change',()=>schedulePrediction(false,80));
  $('heatmapMode').addEventListener('change',()=>{renderHeatmapLegend();draw();updateHoverProbe(pointerScreen);});
  $('heatmapOpacity').addEventListener('input',e=>{$('heatmapOpacityValue').textContent=`${e.target.value}%`;draw();});
  $('contourToggle').addEventListener('change',draw);$('deadZoneToggle').addEventListener('change',draw);
  $('captureABtn').addEventListener('click',()=>captureSnapshot('A'));$('captureBBtn').addEventListener('click',()=>captureSnapshot('B'));$('compareToggleBtn').addEventListener('click',toggleCompare);$('clearSnapshotsBtn').addEventListener('click',clearSnapshots);$('exportHeatmapPngBtn').addEventListener('click',exportHeatmapPng);$('exportSiteReportBtn').addEventListener('click',exportSiteReport);
  $('surveyAddPointBtn').addEventListener('click',()=>{surveyClickMode=true;setStatus('Survey mode: click a point on the floor plan to record RSSI');showToast('Click the measurement location on the map.',true);});$('surveyCsvFile').addEventListener('change',e=>{if(e.target.files?.[0])importSurveyCsv(e.target.files[0]);e.target.value='';});$('calibrateSurveyBtn').addEventListener('click',runCalibration);$('suggestMeasureNextBtn').addEventListener('click',suggestMeasureNext);
  $('runOptimizerBtn').addEventListener('click',runOptimizer);$('applyOptimizerBtn').addEventListener('click',applyOptimizerResult);$('clearOptimizerGhostsBtn').addEventListener('click',clearOptimizerSuggestions);$('optimizerFindMinimum').addEventListener('change',e=>{$('optimizerRouterCount').disabled=e.target.checked;});

}
function addSelectedWallOpening(kind){const ids=selectedWallIds();if(ids.length!==1){showToast('Select one wall first.');return;}const w=layout.walls.find(w=>w.id===ids[0]);if(w)addOpening(w,kind);}
function applyRouterPosition(axis,value){const ids=selectedRouterIds();if(ids.length!==1)return;edit(()=>{const r=layout.routers.find(r=>r.id===ids[0]);if(r)r[axis]=value;},'Router moved');}
function init(){try{const saved=localStorage.getItem(STORAGE_KEY);if(saved)layout=normalizeLayout(JSON.parse(saved));}catch(e){layout=blankLayout();}wire();refreshUI();resizeCanvas();if(layout.background_image)loadBackground();setTool('select');showPanel('properties');persist();if(layout.walls.length&&layout.routers.length)schedulePrediction(false,300);}
init();